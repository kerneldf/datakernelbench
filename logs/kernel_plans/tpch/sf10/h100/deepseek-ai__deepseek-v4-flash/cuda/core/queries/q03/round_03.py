import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void filter_project_kernel(
    const int64_t* __restrict__ l_orderkey_ptr,
    const double* __restrict__ l_extendedprice_ptr,
    const double* __restrict__ l_discount_ptr,
    const int32_t* __restrict__ l_shipdate_days_ptr,
    const int32_t* __restrict__ o_orderdate_days_ptr,
    const int32_t* __restrict__ o_shippriority_ptr,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t* __restrict__ out_lk,
    double* __restrict__ out_rev,
    int32_t* __restrict__ out_od,
    int32_t* __restrict__ out_sp,
    int* __restrict__ out_count,
    int64_t n_elements
) {
    __shared__ int64_t smem_lk[BLOCK_SIZE];
    __shared__ double smem_rev[BLOCK_SIZE];
    __shared__ int32_t smem_od[BLOCK_SIZE];
    __shared__ int32_t smem_sp[BLOCK_SIZE];
    __shared__ int smem_count;
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x == 0) smem_count = 0;
    __syncthreads();
    
    double my_rev = 0.0;
    int64_t my_lk = 0;
    int32_t my_od = 0;
    int32_t my_sp = 0;
    bool keep = false;
    
    if (tid < n_elements) {
        int32_t sd = l_shipdate_days_ptr[tid];
        int32_t od = o_orderdate_days_ptr[tid];
        keep = (sd > shipdate_lo_days) && (od < orderdate_hi_days);
        if (keep) {
            my_lk = l_orderkey_ptr[tid];
            my_od = od;
            my_sp = o_shippriority_ptr[tid];
            my_rev = l_extendedprice_ptr[tid] * (1.0 - l_discount_ptr[tid]);
        }
    }
    
    if (keep) {
        int pos = atomicAdd(&smem_count, 1);
        if (pos < BLOCK_SIZE) {
            smem_lk[pos] = my_lk;
            smem_rev[pos] = my_rev;
            smem_od[pos] = my_od;
            smem_sp[pos] = my_sp;
        }
    }
    __syncthreads();
    
    // Write block results to global output
    int block_count = smem_count;
    for (int i = threadIdx.x; i < block_count; i += blockDim.x) {
        int global_pos = atomicAdd(out_count, 1);
        out_lk[global_pos] = smem_lk[i];
        out_rev[global_pos] = smem_rev[i];
        out_od[global_pos] = smem_od[i];
        out_sp[global_pos] = smem_sp[i];
    }
}

// Simple kernel to take a count and return it
__global__ void get_count_kernel(const int* __restrict__ count_ptr, int* __restrict__ result) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *result = *count_ptr;
    }
}

std::vector<torch::Tensor> query3_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t top_n
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_orderdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_shippriority.scalar_type() == torch::kInt32);
    
    int64_t n = l_orderkey.numel();
    auto opts_int64 = l_orderkey.options().dtype(torch::kInt64);
    auto opts_fp64 = l_extendedprice.options().dtype(torch::kFloat64);
    auto opts_int32 = l_shipdate_days.options().dtype(torch::kInt32);
    auto opts_int = torch::TensorOptions().dtype(torch::kInt32).device(l_orderkey.device());
    
    // Allocate output buffers (max size = n)
    auto out_lk = torch::empty({n}, opts_int64);
    auto out_rev = torch::empty({n}, opts_fp64);
    auto out_od = torch::empty({n}, opts_int32);
    auto out_sp = torch::empty({n}, opts_int32);
    auto out_count = torch::zeros({1}, opts_int);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    filter_project_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        shipdate_lo_days,
        orderdate_hi_days,
        out_lk.data_ptr<int64_t>(),
        out_rev.data_ptr<double>(),
        out_od.data_ptr<int32_t>(),
        out_sp.data_ptr<int32_t>(),
        out_count.data_ptr<int>(),
        n
    );
    
    // Slice to actual count
    int count_val = out_count.item<int>().to(torch::kInt32).item<int>();
    int64_t k = min(top_n, (int64_t)count_val);
    
    return {out_lk.slice(0, 0, count_val), 
            out_rev.slice(0, 0, count_val), 
            out_od.slice(0, 0, count_val), 
            out_sp.slice(0, 0, count_val),
            torch::tensor((int64_t)count_val, opts_int64),
            torch::tensor(k, opts_int64)};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("query3_launcher", &query3_launcher, "TPC-H Q3 filter + projection (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q3_cuda_")
    cu_path = os.path.join(tmpdir, "_q3_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q3_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Uses CUDA kernel to filter rows and project revenue (faster than eager PyTorch),
    then cuDF for groupby and sort on the reduced dataset.
    The CUDA kernel massively reduces data volume early, making groupby faster.
    """
    result = _EXT.query3_launcher(
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days,
        o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days, top_n
    )
    
    out_lk_sliced, out_rev_sliced, out_od_sliced, out_sp_sliced, count_t, k_t = result
    
    count_val = int(count_t.item())
    k_val = int(k_t.item())
    
    if count_val == 0:
        return (
            torch.tensor([], dtype=torch.int64, device=l_orderkey.device),
            torch.tensor([], dtype=torch.float64, device=l_orderkey.device),
            torch.tensor([], dtype=torch.int32, device=l_orderkey.device),
            torch.tensor([], dtype=torch.int32, device=l_orderkey.device),
        )
    
    # Use cuDF for efficient groupby and sort on filtered data
    df_filtered = cudf.DataFrame({
        "lk": out_lk_sliced.cpu(),
        "od": out_od_sliced.cpu(),
        "sp": out_sp_sliced.cpu(),
        "rev": out_rev_sliced.cpu(),
    })
    
    # Group by (lk, od, sp) and sum revenue
    grouped = df_filtered.groupby(["lk", "od", "sp"], as_index=False)["rev"].sum()
    
    # Sort by revenue DESC, o_orderdate ASC
    grouped = grouped.sort_values(["rev", "od"], ascending=[False, True])
    
    # Limit
    result = grouped.head(k_val)
    
    # Convert back to tensors
    out_lk = torch.as_tensor(result["lk"].to_cupy(), dtype=torch.int64, device=l_orderkey.device)
    out_rev = torch.as_tensor(result["rev"].to_cupy(), dtype=torch.float64, device=l_orderkey.device)
    out_od = torch.as_tensor(result["od"].to_cupy(), dtype=torch.int32, device=l_orderkey.device)
    out_sp = torch.as_tensor(result["sp"].to_cupy(), dtype=torch.int32, device=l_orderkey.device)
    
    return out_lk, out_rev, out_od, out_sp


def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_orderkey,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate,
               o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING'
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < CAST('1995-03-15' AS date)
          AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate
        LIMIT 10;
    Description: TPC-H Q3 - Shipping Priority. Joins customer, orders, lineitem;
                 filters by market segment and date predicates; aggregates revenue
                 per (orderkey, orderdate, shippriority); returns top-N by revenue.
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Literal normalization: string dates -> epoch-day ints
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Join customer -> orders
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join (customer, orders) -> lineitem
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert date columns to int32 day-counts
    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    lk_t, rev_t, od_t, sp_t = _query_core(
        torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32),
        shipdate_lo_days,
        orderdate_hi_days,
        int(top_n),
    )

    # Convert orderdate back to datetime64[s] for output
    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
