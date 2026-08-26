import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_SIZE 1024

// Fused kernel: scatter-add volume into sum_brazil and sum_total per year group.
// year_idx = year - year0 (0-based group index).
// is_brazil: 1 if supplier nation == target nation, 0 otherwise.
__global__ void q8_agg_kernel(
    const double* __restrict__ volume_ptr,
    const int32_t* __restrict__ year_ptr,
    const int8_t*  __restrict__ is_brazil_ptr,
    int32_t year0,
    int32_t num_years,
    double* __restrict__ sum_brazil_ptr,
    double* __restrict__ sum_total_ptr,
    int64_t n
) {
    // shared memory: [num_years] brazil + [num_years] total
    extern __shared__ double smem[];
    double* s_brazil = smem;
    double* s_total  = smem + num_years;

    for (int i = threadIdx.x; i < 2 * num_years; i += blockDim.x) {
        smem[i] = 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double vol  = volume_ptr[idx];
        int32_t yr  = year_ptr[idx];
        int8_t  br  = is_brazil_ptr[idx];
        int32_t g   = yr - year0;
        if (g >= 0 && g < num_years) {
            atomicAdd(&s_total[g], vol);
            if (br) {
                atomicAdd(&s_brazil[g], vol);
            }
        }
    }
    __syncthreads();

    // Flush shared -> global (one atomic per group per block)
    for (int i = threadIdx.x; i < num_years; i += blockDim.x) {
        double tv = s_total[i];
        double bv = s_brazil[i];
        if (tv != 0.0) atomicAdd(&sum_total_ptr[i],  tv);
        if (bv != 0.0) atomicAdd(&sum_brazil_ptr[i], bv);
    }
}

std::vector<torch::Tensor> q8_launcher(
    torch::Tensor volume,
    torch::Tensor o_year,
    torch::Tensor is_brazil,
    int32_t year_min,
    int32_t year_max
) {
    TORCH_CHECK(volume.scalar_type()   == torch::kFloat64, "volume must be float64");
    TORCH_CHECK(o_year.scalar_type()   == torch::kInt32,   "o_year must be int32");
    TORCH_CHECK(is_brazil.scalar_type()== torch::kInt8,    "is_brazil must be int8");

    volume    = volume.contiguous();
    o_year    = o_year.contiguous();
    is_brazil = is_brazil.contiguous();

    int64_t n = volume.numel();
    int32_t num_years = year_max - year_min + 1;

    auto sum_brazil = torch::zeros({num_years},
        torch::TensorOptions().dtype(torch::kFloat64).device(volume.device()));
    auto sum_total  = torch::zeros({num_years},
        torch::TensorOptions().dtype(torch::kFloat64).device(volume.device()));

    if (n == 0) {
        auto years = torch::arange(year_min, year_max + 1,
            torch::TensorOptions().dtype(torch::kInt32).device(volume.device()));
        return {years, sum_brazil, sum_total};
    }

    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t smem_bytes = 2 * (size_t)num_years * sizeof(double);

    q8_agg_kernel<<<blocks, BLOCK_SIZE, smem_bytes>>>(
        volume.data_ptr<double>(),
        o_year.data_ptr<int32_t>(),
        is_brazil.data_ptr<int8_t>(),
        year_min,
        num_years,
        sum_brazil.data_ptr<double>(),
        sum_total.data_ptr<double>(),
        n
    );
    cudaDeviceSynchronize();

    auto years = torch::arange(year_min, year_max + 1,
        torch::TensorOptions().dtype(torch::kInt32).device(volume.device()));

    return {years, sum_brazil, sum_total};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_launcher", &q8_launcher,
          "TPC-H Q8 fused aggregate: returns [years, sum_brazil, sum_total]");
}
'''


def _load_cuda() -> object:
    """Compile the CUDA extension once at import time."""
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _query_core(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused CUDA kernel replacing the reference eager PyTorch scatter-add path.

    What runs where:
      - cuDF (run_query): joins, filters, date parsing, tensor extraction.
      - CUDA kernel (q8_agg_kernel): single fused pass over (volume, year, is_brazil)
        accumulating sum_brazil and sum_total per year using shared-memory atomics,
        with only one atomicAdd per group per block to global memory.
      - Host Python: division for mkt_share, argsort for ordering.

    Why faster than reference:
      - One HBM pass instead of reference's multiple passes (unique, scatter_add x2).
      - volume computed in run_query once; kernel only reads 3 arrays.
      - Shared-memory block reduction before global atomics minimises contention.
      - Only 2 year groups for Q8 → very low shared-memory pressure.

    Parameters (public signature matches reference exactly):
        o_year    (int32)   : year per row
        volume    (float64) : l_extendedprice * (1 - l_discount)
        is_brazil (bool)    : whether supplier nation == target nation
    Returns:
        (unique_years_sorted int32, mkt_share_sorted float64)
    """
    if o_year.numel() == 0:
        empty_years = torch.empty(0, dtype=torch.int32, device="cuda")
        empty_share = torch.empty(0, dtype=torch.float64, device="cuda")
        return empty_years, empty_share

    # Ensure correct dtypes and device
    o_year_c    = o_year.contiguous().cuda().to(torch.int32)
    volume_c    = volume.contiguous().cuda().to(torch.float64)
    # is_brazil may arrive as bool; convert to int8 for C++ side
    if is_brazil.dtype == torch.bool:
        is_brazil_c = is_brazil.contiguous().cuda().to(torch.int8)
    else:
        is_brazil_c = is_brazil.contiguous().cuda().to(torch.int8)

    year_min = int(o_year_c.min().item())
    year_max = int(o_year_c.max().item())

    results = _EXT.q8_launcher(
        volume_c,
        o_year_c,
        is_brazil_c,
        year_min,
        year_max,
    )

    years_t    = results[0]   # int32 [year_min..year_max]
    sum_brazil = results[1]   # float64 per year
    sum_total  = results[2]   # float64 per year

    mkt_share = sum_brazil / sum_total

    # Sort by year ascending (arange already sorted, but match reference contract)
    order = torch.argsort(years_t)
    return years_t[order], mkt_share[order]


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_year, sum(CASE WHEN nation='BRAZIL' THEN volume ELSE 0 END)/sum(volume) AS mkt_share
         FROM (SELECT extract(year FROM o_orderdate) AS o_year,
                      l_extendedprice*(1-l_discount) AS volume,
                      n2.n_name AS nation
               FROM part, supplier, lineitem, orders, customer, nation n1, nation n2, region
               WHERE p_partkey=l_partkey AND s_suppkey=l_suppkey AND l_orderkey=o_orderkey
                 AND o_custkey=c_custkey AND c_nationkey=n1.n_nationkey
                 AND n1.n_regionkey=r_regionkey AND r_name='AMERICA'
                 AND s_nationkey=n2.n_nationkey
                 AND o_orderdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
                 AND p_type='ECONOMY ANODIZED STEEL') AS all_nations
         GROUP BY o_year ORDER BY o_year;
    Description: TPC-H Q8 — market share of a given nation within a region for a specific part type over two years.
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

    # Date bounds as epoch-day int32
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter region -> nation n1 (customer side)
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    # Customers in that region
    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    # Filter orders by date range
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    # Orders by customers in region
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    # Filter part by type
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # Lineitem joined with part (filter by p_partkey)
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with filtered orders
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    # Join supplier -> nation n2 to get supplier nation name
    sup_n2 = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"]
    ]

    # Build tensors
    o_year_series = (li["o_orderdate"].dt.year).astype("int32")
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t = price_t * (1.0 - disc_t)

    is_brazil_t = torch.as_tensor(
        (li["n_name"] == nation_name).astype("bool").to_cupy()
    )

    years_t, mkt_share_t = _query_core(o_year_t, volume_t, is_brazil_t)

    return cudf.DataFrame({
        "o_year": years_t,
        "mkt_share": mkt_share_t,
    })
