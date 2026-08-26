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

// Fused kernel: given post-join arrays (volume, is_brazil, o_year),
// accumulate per-year sum_brazil and sum_total into fixed-size buckets.
// We only have 2 years (1995, 1996), so year index = o_year - base_year.
// num_years is small (<=8 for safety), stored in shared memory then atomicAdd globally.
__global__ void q8_agg_kernel(
    const double* __restrict__ volume_ptr,
    const int8_t*  __restrict__ is_brazil_ptr,
    const int32_t* __restrict__ o_year_ptr,
    int32_t base_year,
    int32_t num_years,
    double* __restrict__ sum_brazil_ptr,  // [num_years]
    double* __restrict__ sum_total_ptr,   // [num_years]
    int64_t n_elements
) {
    // Shared memory: 2 arrays of size num_years, but num_years<=8 so allocate fixed
    __shared__ double s_brazil[8];
    __shared__ double s_total[8];

    // Initialize shared memory
    if (threadIdx.x < 8) {
        s_brazil[threadIdx.x] = 0.0;
        s_total[threadIdx.x]  = 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_elements) {
        double vol = volume_ptr[idx];
        int8_t ib  = is_brazil_ptr[idx];
        int32_t yr = o_year_ptr[idx];
        int32_t slot = yr - base_year;
        if (slot >= 0 && slot < num_years) {
            atomicAdd(&s_total[slot],  vol);
            if (ib) atomicAdd(&s_brazil[slot], vol);
        }
    }
    __syncthreads();

    // One thread per slot writes to global
    if (threadIdx.x < (unsigned)num_years) {
        atomicAdd(&sum_brazil_ptr[threadIdx.x], s_brazil[threadIdx.x]);
        atomicAdd(&sum_total_ptr[threadIdx.x],  s_total[threadIdx.x]);
    }
}

// Launcher: returns two tensors [num_years] for sum_brazil and sum_total
std::vector<torch::Tensor> q8_launcher(
    torch::Tensor volume,       // float64, CUDA
    torch::Tensor is_brazil,    // int8,    CUDA
    torch::Tensor o_year,       // int32,   CUDA
    int32_t base_year,
    int32_t num_years
) {
    TORCH_CHECK(volume.scalar_type() == torch::kFloat64, "volume must be float64");
    TORCH_CHECK(is_brazil.scalar_type() == torch::kInt8, "is_brazil must be int8");
    TORCH_CHECK(o_year.scalar_type() == torch::kInt32, "o_year must be int32");
    TORCH_CHECK(volume.is_cuda(), "volume must be on CUDA");
    TORCH_CHECK(is_brazil.is_cuda(), "is_brazil must be on CUDA");
    TORCH_CHECK(o_year.is_cuda(), "o_year must be on CUDA");
    TORCH_CHECK(num_years <= 8, "num_years must be <= 8");

    volume    = volume.contiguous();
    is_brazil = is_brazil.contiguous();
    o_year    = o_year.contiguous();

    int64_t n = volume.numel();

    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(volume.device());
    auto sum_brazil = torch::zeros({num_years}, opts);
    auto sum_total  = torch::zeros({num_years}, opts);

    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q8_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        volume.data_ptr<double>(),
        is_brazil.data_ptr<int8_t>(),
        o_year.data_ptr<int32_t>(),
        base_year,
        num_years,
        sum_brazil.data_ptr<double>(),
        sum_total.data_ptr<double>(),
        n
    );
    cudaDeviceSynchronize();

    return {sum_brazil, sum_total};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_launcher", &q8_launcher, "TPC-H Q8 market share aggregation (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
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
    SQL:
        SELECT o_year,
               sum(CASE WHEN nation='BRAZIL' THEN volume ELSE 0 END) / sum(volume) AS mkt_share
        FROM (
            SELECT extract(year FROM o_orderdate) AS o_year,
                   l_extendedprice*(1-l_discount) AS volume,
                   n2.n_name AS nation
            FROM part, supplier, lineitem, orders, customer, nation n1, nation n2, region
            WHERE p_partkey=l_partkey AND s_suppkey=l_suppkey AND l_orderkey=o_orderkey
              AND o_custkey=c_custkey AND c_nationkey=n1.n_nationkey
              AND n1.n_regionkey=r_regionkey AND r_name='AMERICA'
              AND s_nationkey=n2.n_nationkey
              AND o_orderdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
              AND p_type='ECONOMY ANODIZED STEEL'
        ) AS all_nations
        GROUP BY o_year ORDER BY o_year;

    Description:
        TPC-H Q8 — market share of a given nation within a region for a specific part type.

        Pipeline:
          1. cuDF: dimension-table joins (region, nation, customer, part, supplier) to
             produce a compacted fact table with columns [o_year (int32), volume (float64),
             is_brazil (bool)].  These joins are cheap (small tables) and string-heavy.
          2. CUDA fused kernel: one pass over the compacted arrays; per-block shared-memory
             accumulation into per-year buckets (max 8 years), then one atomicAdd per block
             per year to global accumulators.  This eliminates multiple eager PyTorch
             scatter_add passes and avoids writing temporary masked tensors.
          3. Host: divide sum_brazil / sum_total, build output cudf.DataFrame.

        Memory-bound hot path: the kernel reads 3 arrays (volume f64, is_brazil i8, year i32)
        in one coalesced pass — ~13 bytes/row — with no intermediates written back to HBM.

    Params:
        region_name   (str): region filter for customer's nation (default "AMERICA").
        part_type     (str): part type filter (default "ECONOMY ANODIZED STEEL").
        nation_name   (str): nation whose market share is computed via supplier (default "BRAZIL").
        orderdate_lo  (str): order date lower bound inclusive (default "1995-01-01").
        orderdate_hi  (str): order date upper bound inclusive (default "1996-12-31").
    """
    df_part     = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders   = tables["orders"]
    df_customer = tables["customer"]
    df_nation   = tables["nation"]
    df_region   = tables["region"]

    # --- Date bounds as epoch-day int32 ---
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # ------------------------------------------------------------------ #
    # cuDF join pipeline (small dimension tables first to reduce data)    #
    # ------------------------------------------------------------------ #

    # 1) Region -> nation n1 (customer side)
    region_f = df_region.loc[df_region["r_name"] == region_name, ["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ]  # ~5 rows

    # 2) Customers in that region
    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n_nationkey")[
        ["c_custkey"]
    ]  # ~300k rows

    # 3) Filter orders by date range using epoch-day comparison
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    mask_o = (o_days >= lo_days) & (o_days <= hi_days)
    orders_f = df_orders.loc[mask_o, ["o_orderkey", "o_custkey", "o_orderdate"]]

    # 4) Keep only orders from customers in the region
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    # 5) Filter part by type (small result)
    part_f = df_part.loc[df_part["p_type"] == part_type, ["p_partkey"]]

    # 6) Lineitem x part_f  (filter by partkey)
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # 7) Lineitem x orders_f
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    # 8) Supplier x nation n2  (supplier nation name)
    sup_n2 = df_supplier.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[["s_suppkey", "n_name"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"]
    ]

    # ------------------------------------------------------------------ #
    # Build GPU tensors for the fused CUDA kernel                        #
    # ------------------------------------------------------------------ #
    o_year_series = li["o_orderdate"].dt.year.astype("int32")
    o_year_t   = torch.as_tensor(o_year_series.to_cupy(),             dtype=torch.int32)
    price_t    = torch.as_tensor(li["l_extendedprice"].to_cupy(),     dtype=torch.float64)
    disc_t     = torch.as_tensor(li["l_discount"].to_cupy(),          dtype=torch.float64)
    volume_t   = price_t * (1.0 - disc_t)

    is_brazil_cu = (li["n_name"] == nation_name).astype("int8")
    is_brazil_t  = torch.as_tensor(is_brazil_cu.to_cupy(), dtype=torch.int8)

    # Determine year range (should be 1995..1996 for default params, but generalise)
    if o_year_t.numel() == 0:
        return cudf.DataFrame({"o_year": [], "mkt_share": []})

    base_year  = int(o_year_t.min().item())
    max_year   = int(o_year_t.max().item())
    num_years  = max_year - base_year + 1
    # Guard: kernel supports up to 8 years
    if num_years > 8:
        num_years = 8

    # ------------------------------------------------------------------ #
    # Fused CUDA kernel: one pass, shared-memory per-year accumulation   #
    # ------------------------------------------------------------------ #
    results = _EXT.q8_launcher(
        volume_t, is_brazil_t, o_year_t,
        base_year, num_years,
    )
    sum_brazil = results[0]  # [num_years], float64
    sum_total  = results[1]  # [num_years], float64

    # ------------------------------------------------------------------ #
    # Build output (only years with data)                                 #
    # ------------------------------------------------------------------ #
    # Find which year slots have any rows
    has_data = sum_total > 0.0
    year_indices = torch.nonzero(has_data, as_tuple=False).squeeze(1)

    years_t     = (year_indices + base_year).to(torch.int32)
    mkt_share_t = sum_brazil[year_indices] / sum_total[year_indices]

    # Sort by year (already in order since we iterate slots 0..num_years-1)
    order = torch.argsort(years_t)
    years_t     = years_t[order]
    mkt_share_t = mkt_share_t[order]

    return cudf.DataFrame({
        "o_year":    years_t,
        "mkt_share": mkt_share_t,
    })
