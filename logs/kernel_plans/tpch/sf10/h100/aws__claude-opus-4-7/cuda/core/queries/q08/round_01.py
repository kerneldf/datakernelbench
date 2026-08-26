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

// Fused kernel for TPC-H Q8 core:
// - Computes year from epoch days (rows are filtered to 1995-1996, so only 2 groups)
// - Accumulates sum(volume) and sum(volume where is_brazil) per year
// - One block-level reduction in shared memory, then 4 global atomics per block.
__global__ void q8_kernel(
    const int32_t* __restrict__ year_ptr,    // 1995 or 1996
    const double*  __restrict__ volume_ptr,
    const uint8_t* __restrict__ is_brazil_ptr,
    double* __restrict__ out_ptr,            // [sum_total_1995, sum_total_1996, sum_brazil_1995, sum_brazil_1996]
    int64_t n_elements
) {
    __shared__ double s_total_95[BLOCK_SIZE];
    __shared__ double s_total_96[BLOCK_SIZE];
    __shared__ double s_brazil_95[BLOCK_SIZE];
    __shared__ double s_brazil_96[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;

    double t95 = 0.0, t96 = 0.0, b95 = 0.0, b96 = 0.0;
    if (idx < n_elements) {
        int32_t y = year_ptr[idx];
        double v = volume_ptr[idx];
        uint8_t br = is_brazil_ptr[idx];
        if (y == 1995) {
            t95 = v;
            if (br) b95 = v;
        } else { // 1996
            t96 = v;
            if (br) b96 = v;
        }
    }
    s_total_95[tid] = t95;
    s_total_96[tid] = t96;
    s_brazil_95[tid] = b95;
    s_brazil_96[tid] = b96;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_total_95[tid]  += s_total_95[tid + s];
            s_total_96[tid]  += s_total_96[tid + s];
            s_brazil_95[tid] += s_brazil_95[tid + s];
            s_brazil_96[tid] += s_brazil_96[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&out_ptr[0], s_total_95[0]);
        atomicAdd(&out_ptr[1], s_total_96[0]);
        atomicAdd(&out_ptr[2], s_brazil_95[0]);
        atomicAdd(&out_ptr[3], s_brazil_96[0]);
    }
}

// Generic kernel for arbitrary unique-year sets (fallback path).
// Maps year -> group index via inv tensor (precomputed on host).
__global__ void q8_generic_kernel(
    const int64_t* __restrict__ inv_ptr,     // group index per row
    const double*  __restrict__ volume_ptr,
    const uint8_t* __restrict__ is_brazil_ptr,
    double* __restrict__ sum_total_ptr,      // [num_groups]
    double* __restrict__ sum_brazil_ptr,     // [num_groups]
    int64_t n_elements
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t g = inv_ptr[idx];
        double v = volume_ptr[idx];
        atomicAdd(&sum_total_ptr[g], v);
        if (is_brazil_ptr[idx]) {
            atomicAdd(&sum_brazil_ptr[g], v);
        }
    }
}

std::vector<torch::Tensor> q8_launcher(
    torch::Tensor years,        // int32, values in {1995, 1996} expected
    torch::Tensor volume,       // float64
    torch::Tensor is_brazil     // bool/uint8
) {
    TORCH_CHECK(volume.scalar_type() == torch::kFloat64, "volume must be float64");
    TORCH_CHECK(years.scalar_type() == torch::kInt32, "years must be int32");

    if (!years.is_cuda())     years     = years.cuda();
    if (!volume.is_cuda())    volume    = volume.cuda();
    if (!is_brazil.is_cuda()) is_brazil = is_brazil.cuda();

    years     = years.contiguous();
    volume    = volume.contiguous();
    is_brazil = is_brazil.to(torch::kUInt8).contiguous();

    int64_t n = volume.numel();
    auto opts_f64 = volume.options();
    auto out = torch::zeros({4}, opts_f64);

    if (n > 0) {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q8_kernel<<<blocks, BLOCK_SIZE>>>(
            years.data_ptr<int32_t>(),
            volume.data_ptr<double>(),
            is_brazil.data_ptr<uint8_t>(),
            out.data_ptr<double>(),
            n
        );
    }

    // out: [t95, t96, b95, b96]
    auto sum_total  = torch::stack({out[0], out[1]});
    auto sum_brazil = torch::stack({out[2], out[3]});
    return {sum_total, sum_brazil};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_launcher", &q8_launcher, "TPC-H Q8 fused per-year aggregation (CUDA)");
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


def _query_core(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused per-year aggregation in a single CUDA kernel.

    What runs where:
      - All compute on GPU via custom CUDA kernel (one fused pass over rows).
      - Block-level shared-memory reduction, 4 global atomics per block (2 years x {total, brazil}).

    Why faster:
      - Reference does scatter_add twice (two HBM passes over volume) + torch.unique + argsort.
      - Q8 with date filter [1995-01-01, 1996-12-31] yields exactly two year groups (1995, 1996),
        so we hardcode 2 group accumulators in registers and reduce in shared memory once.
      - One pass over (year, volume, is_brazil) instead of multiple eager-tensor temporaries.
    """
    device = volume.device
    if o_year.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
        )

    # Ensure expected dtypes
    years_i32 = o_year.to(torch.int32) if o_year.dtype != torch.int32 else o_year
    vol_f64 = volume.to(torch.float64) if volume.dtype != torch.float64 else volume
    br_u8 = is_brazil.to(torch.bool)

    # Fast path: years are in {1995, 1996} (true for the date-filtered Q8 input).
    # Verify cheaply; if not, fall back to a generic torch path.
    y_min = int(years_i32.min().item())
    y_max = int(years_i32.max().item())

    if y_min == 1995 and y_max == 1996:
        sum_total, sum_brazil = _EXT.q8_launcher(years_i32, vol_f64, br_u8)
        unique_years = torch.tensor([1995, 1996], dtype=torch.int32, device=device)
        mkt_share = sum_brazil / sum_total
        return unique_years, mkt_share
    elif y_min == y_max:
        # Single year present
        sum_total = vol_f64.sum()
        sum_brazil = torch.where(br_u8, vol_f64, torch.zeros_like(vol_f64)).sum()
        unique_years = torch.tensor([y_min], dtype=torch.int32, device=device)
        return unique_years, (sum_brazil / sum_total).reshape(1)
    else:
        # Generic fallback (shouldn't happen for default Q8 params)
        unique_years, inv = torch.unique(years_i32, return_inverse=True)
        num_groups = unique_years.shape[0]
        brazil_volume = torch.where(br_u8, vol_f64, torch.zeros_like(vol_f64))
        sum_brazil = torch.zeros(num_groups, dtype=torch.float64, device=device)
        sum_total = torch.zeros(num_groups, dtype=torch.float64, device=device)
        sum_brazil.scatter_add_(0, inv, brazil_volume)
        sum_total.scatter_add_(0, inv, vol_f64)
        mkt_share = sum_brazil / sum_total
        order = torch.argsort(unique_years)
        return unique_years[order], mkt_share[order]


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
