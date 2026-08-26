import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define NUM_GROUPS 8  // supp(2) * cust(2) * year(2)

// Fused kernel:
//   - Filter by shipdate range
//   - Compute volume = price * (1 - disc)
//   - Compute year from epoch days (Hinnant civil_from_days)
//   - Build group key: supp*4 + cust*2 + (year-1995)
//   - Block-level reduction per group, one atomicAdd per group per block
__global__ void q7_kernel(
    const int32_t* __restrict__ supp_ptr,
    const int32_t* __restrict__ cust_ptr,
    const int32_t* __restrict__ ship_ptr,
    const double*  __restrict__ price_ptr,
    const double*  __restrict__ disc_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_ptr,  // [NUM_GROUPS]
    int64_t n_elements
) {
    __shared__ double s_rev[NUM_GROUPS][BLOCK_SIZE];

    int tid = threadIdx.x;

    // Initialize per-thread per-group accumulators
    double local[NUM_GROUPS];
    #pragma unroll
    for (int g = 0; g < NUM_GROUPS; ++g) local[g] = 0.0;

    int64_t idx = blockIdx.x * (int64_t)blockDim.x + tid;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t i = idx; i < n_elements; i += stride) {
        int32_t sd = ship_ptr[i];
        if (sd < date_lo || sd > date_hi) continue;

        // Load rest only if predicate passed
        int32_t supp = supp_ptr[i];
        int32_t cust = cust_ptr[i];
        double price = price_ptr[i];
        double disc  = disc_ptr[i];
        double volume = price * (1.0 - disc);

        // civil_from_days: compute year from days since 1970-01-01
        int64_t days = (int64_t)sd + 719468;
        int64_t era = (days >= 0 ? days : days - 146096) / 146097;
        int64_t doe = days - era * 146097;                       // [0, 146096]
        int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;  // [0, 399]
        int64_t y = yoe + era * 400;
        int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);   // [0, 365]
        int64_t mp = (5 * doy + 2) / 153;                        // [0, 11]
        int64_t m = mp < 10 ? mp + 3 : mp - 9;
        int64_t year = (m <= 2) ? y + 1 : y;

        int year_off = (int)(year - 1995);
        if (year_off < 0 || year_off > 1) continue;

        int key = supp * 4 + cust * 2 + year_off;
        if (key >= 0 && key < NUM_GROUPS) {
            local[key] += volume;
        }
    }

    // Block reduction: for each group, sum across threads
    #pragma unroll
    for (int g = 0; g < NUM_GROUPS; ++g) {
        s_rev[g][tid] = local[g];
    }
    __syncthreads();

    // Tree reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int g = 0; g < NUM_GROUPS; ++g) {
                s_rev[g][tid] += s_rev[g][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        #pragma unroll
        for (int g = 0; g < NUM_GROUPS; ++g) {
            double v = s_rev[g][0];
            if (v != 0.0) atomicAdd(&out_ptr[g], v);
        }
    }
}

torch::Tensor q7_launcher(
    torch::Tensor supp,
    torch::Tensor cust,
    torch::Tensor ship,
    torch::Tensor price,
    torch::Tensor disc,
    int64_t date_lo,
    int64_t date_hi
) {
    TORCH_CHECK(supp.scalar_type() == torch::kInt32);
    TORCH_CHECK(cust.scalar_type() == torch::kInt32);
    TORCH_CHECK(ship.scalar_type() == torch::kInt32);
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(disc.scalar_type() == torch::kFloat64);

    supp = supp.contiguous();
    cust = cust.contiguous();
    ship = ship.contiguous();
    price = price.contiguous();
    disc = disc.contiguous();

    int64_t n = supp.numel();
    auto out = torch::zeros({NUM_GROUPS}, price.options());

    if (n == 0) return out;

    // Cap grid for grid-stride loop
    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 4096) blocks = 4096;

    q7_kernel<<<(int)blocks, BLOCK_SIZE>>>(
        supp.data_ptr<int32_t>(),
        cust.data_ptr<int32_t>(),
        ship.data_ptr<int32_t>(),
        price.data_ptr<double>(),
        disc.data_ptr<double>(),
        (int32_t)date_lo,
        (int32_t)date_hi,
        out.data_ptr<double>(),
        n
    );

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 fused filter+year+groupby (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q7_cuda_")
    cu_path = os.path.join(tmpdir, "_q7_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q7_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_a: str = "FRANCE",
    nation_b: str = "GERMANY",
    shipdate_lo: str = "1995-01-01",
    shipdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q7 - shipping revenue between two nation pairs by year.

    Description:
      cuDF performs the small joins (supplier↔nation, customer↔nation, lineitem↔supplier,
      orders↔customer, lineitem↔orders) and pair filtering. The hot path - filtering by
      shipdate, computing volume = price*(1-disc), extracting year via Hinnant
      civil_from_days, and grouping into the 8-cell (supp,cust,year) histogram - runs as
      ONE fused CUDA kernel. Per-thread group accumulators are reduced via shared memory,
      with one atomicAdd per (block, group), minimizing global atomic traffic. This
      replaces multiple eager torch passes (filter, gather, multiply, divmod chains,
      scatter_add) with a single bandwidth-efficient sweep.

    Params:
      nation_a (str): first nation name (encoded as 0).
      nation_b (str): second nation name (encoded as 1).
      shipdate_lo (str): inclusive lower bound for l_shipdate.
      shipdate_hi (str): inclusive upper bound for l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ]

    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "s_nationkey", "n_name": "supp_nation"}),
        on="s_nationkey",
    )

    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "c_nationkey", "n_name": "cust_nation"}),
        on="c_nationkey",
    )

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    # Pre-filter shipdate in cuDF as well to shrink merges (correctness preserved; range is inclusive)
    li = li[(li["l_shipdate"] >= pd.to_datetime(shipdate_lo)) & (li["l_shipdate"] <= pd.to_datetime(shipdate_hi))]
    li = li.merge(sup[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")

    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey"
    )

    joined = li.merge(oc[["o_orderkey", "cust_nation"]], left_on="l_orderkey", right_on="o_orderkey")

    pair_mask = (
        ((joined["supp_nation"] == nation_a) & (joined["cust_nation"] == nation_b))
        | ((joined["supp_nation"] == nation_b) & (joined["cust_nation"] == nation_a))
    )
    joined = joined[pair_mask]

    n_rows = len(joined)
    if n_rows == 0:
        return cudf.DataFrame({
            "supp_nation": cudf.Series([], dtype="object"),
            "cust_nation": cudf.Series([], dtype="object"),
            "l_year": cudf.Series([], dtype="int32"),
            "revenue": cudf.Series([], dtype="float64"),
        })

    supp_code = (joined["supp_nation"] == nation_b).astype("int32")
    cust_code = (joined["cust_nation"] == nation_b).astype("int32")
    l_shipdate_days = (joined["l_shipdate"].astype("int64") // 86400).astype("int32")

    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int32)
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    revenue = _EXT.q7_launcher(
        supp_t, cust_t, ship_t, price_t, disc_t,
        int(shipdate_lo_days), int(shipdate_hi_days),
    )  # shape [8], float64, on GPU

    # Build output for valid + non-zero groups
    rev_cpu = revenue.cpu().numpy()
    out_supp_names = []
    out_cust_names = []
    out_years = []
    out_revs = []
    for g in range(8):
        s = g // 4
        c = (g // 2) % 2
        y = (g % 2) + 1995
        valid_pair = (s == 0 and c == 1) or (s == 1 and c == 0)
        if not valid_pair:
            continue
        v = float(rev_cpu[g])
        if v == 0.0:
            continue
        out_supp_names.append(nation_a if s == 0 else nation_b)
        out_cust_names.append(nation_a if c == 0 else nation_b)
        out_years.append(y)
        out_revs.append(v)

    result = cudf.DataFrame({
        "supp_nation": cudf.Series(out_supp_names),
        "cust_nation": cudf.Series(out_cust_names),
        "l_year": cudf.Series(out_years, dtype="int32"),
        "revenue": cudf.Series(out_revs, dtype="float64"),
    })

    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
