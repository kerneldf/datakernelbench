import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>

#define BLOCK_SIZE 256

// Fused kernel: for each lineitem row already joined with year & is_brazil flag,
// accumulate sum_brazil and sum_total per year.
// Years are mapped to small group ids (0..NGROUPS-1) on the host.
__global__ void q8_agg_kernel(
    const double*  __restrict__ volume_ptr,
    const int32_t* __restrict__ year_gid_ptr,   // group id per row
    const uint8_t* __restrict__ is_brazil_ptr,  // 0/1
    int32_t n_groups,
    double* __restrict__ sum_brazil,            // [n_groups]
    double* __restrict__ sum_total,             // [n_groups]
    int64_t n_elements
) {
    extern __shared__ double smem[];
    double* s_brazil = smem;
    double* s_total  = smem + n_groups;

    for (int i = threadIdx.x; i < n_groups; i += blockDim.x) {
        s_brazil[i] = 0.0;
        s_total[i]  = 0.0;
    }
    __syncthreads();

    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n_elements; i += stride) {
        int32_t g = year_gid_ptr[i];
        if (g >= 0 && g < n_groups) {
            double v = volume_ptr[i];
            atomicAdd(&s_total[g], v);
            if (is_brazil_ptr[i]) {
                atomicAdd(&s_brazil[g], v);
            }
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_groups; i += blockDim.x) {
        atomicAdd(&sum_brazil[i], s_brazil[i]);
        atomicAdd(&sum_total[i],  s_total[i]);
    }
}

// Compute volume = price * (1 - discount), year_gid from orderdate days, is_brazil from n_name match.
// All inputs already aligned per row.
__global__ void q8_project_kernel(
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ disc_ptr,
    double* __restrict__ volume_ptr,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n_elements; i += stride) {
        volume_ptr[i] = price_ptr[i] * (1.0 - disc_ptr[i]);
    }
}

std::vector<torch::Tensor> q8_agg_launcher(
    torch::Tensor volume,
    torch::Tensor year_gid,
    torch::Tensor is_brazil,
    int64_t n_groups
) {
    TORCH_CHECK(volume.is_cuda());
    TORCH_CHECK(volume.scalar_type() == torch::kFloat64);
    TORCH_CHECK(year_gid.scalar_type() == torch::kInt32);
    TORCH_CHECK(is_brazil.scalar_type() == torch::kUInt8);

    volume = volume.contiguous();
    year_gid = year_gid.contiguous();
    is_brazil = is_brazil.contiguous();

    int64_t n = volume.numel();
    auto opts = volume.options();
    auto sum_brazil = torch::zeros({n_groups}, opts);
    auto sum_total  = torch::zeros({n_groups}, opts);

    if (n == 0) {
        return {sum_brazil, sum_total};
    }

    int threads = BLOCK_SIZE;
    int blocks = (int)((n + threads - 1) / threads);
    if (blocks > 65535) blocks = 65535;

    size_t shmem_bytes = sizeof(double) * 2 * (size_t)n_groups;
    q8_agg_kernel<<<blocks, threads, shmem_bytes>>>(
        volume.data_ptr<double>(),
        year_gid.data_ptr<int32_t>(),
        is_brazil.data_ptr<uint8_t>(),
        (int32_t)n_groups,
        sum_brazil.data_ptr<double>(),
        sum_total.data_ptr<double>(),
        n
    );
    return {sum_brazil, sum_total};
}

torch::Tensor q8_project_launcher(
    torch::Tensor price,
    torch::Tensor disc
) {
    TORCH_CHECK(price.is_cuda());
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(disc.scalar_type()  == torch::kFloat64);
    price = price.contiguous();
    disc  = disc.contiguous();
    int64_t n = price.numel();
    auto volume = torch::empty({n}, price.options());
    if (n == 0) return volume;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    if (blocks > 65535) blocks = 65535;
    q8_project_kernel<<<blocks, threads>>>(
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        volume.data_ptr<double>(),
        n
    );
    return volume;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_agg_launcher", &q8_agg_launcher, "TPC-H Q8 fused aggregation");
    m.def("q8_project_launcher", &q8_project_launcher, "TPC-H Q8 volume projection");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q8_cuda_")
    cu_path = os.path.join(tmpdir, "_q8_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q8_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q8 — market share of a given nation within a region for a specific
         part type over the given orderdate range.
    Description:
        - cuDF performs the small-table joins and large-table semi-join filters
          (region->nation->customer->orders, part->lineitem, supplier->nation).
        - The final fused GPU pass is a custom CUDA kernel:
            * project volume = l_extendedprice * (1 - l_discount)
            * aggregate sum_brazil / sum_total per o_year using shared-memory
              per-block accumulators (small group cardinality, typically 2 years),
              one atomicAdd per (block, group) into the global output.
        - Result is divided on host and returned as a small cuDF DataFrame.
    Params:
        region_name (str): region filter for customer's nation.
        part_type (str): part type filter.
        nation_name (str): nation whose market share is computed (supplier nation).
        orderdate_lo (str): order date lower bound (inclusive).
        orderdate_hi (str): order date upper bound (inclusive).
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # --- region -> nation n1 (customer side) ---
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    # --- orders filtered by date range and customer-region ---
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    mask = (o_days >= lo_days) & (o_days <= hi_days)
    orders_f = df_orders[mask][["o_orderkey", "o_custkey", "o_orderdate"]]
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    # --- part filter -> lineitem ---
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # --- lineitem ⋈ orders_f ---
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    # --- supplier -> nation n2 ---
    sup_n2 = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"]
    ]

    n_rows = len(li)
    if n_rows == 0:
        return cudf.DataFrame({
            "o_year": cudf.Series([], dtype="int32"),
            "mkt_share": cudf.Series([], dtype="float64"),
        })

    # Year extraction on cuDF (fast). Map to dense group ids on host.
    year_series = li["o_orderdate"].dt.year.astype("int32")
    # Distinct years from the parameter range, sorted ascending.
    lo_year = pd.to_datetime(orderdate_lo).year
    hi_year = pd.to_datetime(orderdate_hi).year
    years_list = list(range(lo_year, hi_year + 1))
    n_groups = len(years_list)

    # Build year_gid: for each row, gid = year - lo_year (clip to invalid otherwise).
    year_gid_series = (year_series - lo_year).astype("int32")

    is_brazil_series = (li["n_name"] == nation_name).astype("uint8")

    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t  = torch.as_tensor(li["l_discount"].to_cupy(),       dtype=torch.float64)
    year_gid_t = torch.as_tensor(year_gid_series.to_cupy(), dtype=torch.int32)
    is_brazil_t = torch.as_tensor(is_brazil_series.to_cupy(), dtype=torch.uint8)

    # Project volume on GPU
    volume_t = _EXT.q8_project_launcher(price_t, disc_t)

    # Fused agg per group
    sums = _EXT.q8_agg_launcher(volume_t, year_gid_t, is_brazil_t, n_groups)
    sum_brazil_t = sums[0]
    sum_total_t  = sums[1]

    # Avoid div-by-zero
    denom = torch.where(sum_total_t == 0, torch.ones_like(sum_total_t), sum_total_t)
    mkt_share_t = sum_brazil_t / denom
    mkt_share_t = torch.where(sum_total_t == 0, torch.zeros_like(mkt_share_t), mkt_share_t)

    years_t = torch.tensor(years_list, dtype=torch.int32, device=mkt_share_t.device)

    # Filter out groups with zero total (no rows landed in that bucket) to match
    # reference which only emits years actually present in the data.
    present = sum_total_t > 0
    if not bool(present.all().item()):
        years_t = years_t[present]
        mkt_share_t = mkt_share_t[present]

    return cudf.DataFrame({
        "o_year": years_t,
        "mkt_share": mkt_share_t,
    })
