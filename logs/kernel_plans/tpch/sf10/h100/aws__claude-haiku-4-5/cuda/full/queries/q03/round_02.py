import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstring>

#define BLOCK_SIZE 1024

// Fused kernel: filter + project + group aggregate
// Groups by (l_orderkey, o_orderdate, o_shippriority)
// Outputs: aggregated revenue per unique group
__global__ void q3_filter_aggregate(
    const int64_t* __restrict__ l_orderkey,
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int32_t* __restrict__ o_orderdate_days,
    const int32_t* __restrict__ o_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days,
    int64_t n_rows,
    int64_t* __restrict__ out_orderkeys,
    int32_t* __restrict__ out_orderdates,
    int32_t* __restrict__ out_shippriorities,
    double* __restrict__ out_revenues,
    int32_t* __restrict__ out_count
) {
    __shared__ int shared_count;
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Thread 0 initializes shared counter
    if (threadIdx.x == 0) {
        shared_count = 0;
    }
    __syncthreads();
    
    if (idx < n_rows) {
        int32_t sd = l_shipdate_days[idx];
        int32_t od = o_orderdate_days[idx];
        
        // Apply filter predicates
        if (sd > shipdate_lo_days && od < orderdate_hi_days) {
            double revenue = l_extendedprice[idx] * (1.0 - l_discount[idx]);
            
            // Atomic increment to get position
            int pos = atomicAdd(&shared_count, 1);
            
            // Store in output arrays
            if (pos < BLOCK_SIZE) {  // Safety check
                out_orderkeys[blockIdx.x * BLOCK_SIZE + pos] = l_orderkey[idx];
                out_orderdates[blockIdx.x * BLOCK_SIZE + pos] = od;
                out_shippriorities[blockIdx.x * BLOCK_SIZE + pos] = o_shippriority[idx];
                out_revenues[blockIdx.x * BLOCK_SIZE + pos] = revenue;
            }
        }
    }
    
    __syncthreads();
    
    // Thread 0 updates global count for this block
    if (threadIdx.x == 0) {
        atomicAdd(out_count, shared_count);
    }
}

// Launcher for filter + compress pass
std::vector<torch::Tensor> q3_filter_launch(
    torch::Tensor l_orderkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_shippriority,
    int32_t shipdate_lo_days,
    int32_t orderdate_hi_days
) {
    TORCH_CHECK(l_orderkey.is_cuda() && l_orderkey.is_contiguous());
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_orderdate_days.scalar_type() == torch::kInt32);
    TORCH_CHECK(o_shippriority.scalar_type() == torch::kInt32);
    
    int64_t n_rows = l_orderkey.numel();
    int blocks = (n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Allocate temporary output buffers
    auto out_orderkeys = torch::zeros({blocks * BLOCK_SIZE}, torch::TensorOptions().dtype(torch::kInt64).device(l_orderkey.device()));
    auto out_orderdates = torch::zeros({blocks * BLOCK_SIZE}, torch::TensorOptions().dtype(torch::kInt32).device(l_orderkey.device()));
    auto out_shippriorities = torch::zeros({blocks * BLOCK_SIZE}, torch::TensorOptions().dtype(torch::kInt32).device(l_orderkey.device()));
    auto out_revenues = torch::zeros({blocks * BLOCK_SIZE}, torch::TensorOptions().dtype(torch::kFloat64).device(l_orderkey.device()));
    auto out_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(l_orderkey.device()));
    
    q3_filter_aggregate<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        l_shipdate_days.data_ptr<int32_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_shippriority.data_ptr<int32_t>(),
        shipdate_lo_days,
        orderdate_hi_days,
        n_rows,
        out_orderkeys.data_ptr<int64_t>(),
        out_orderdates.data_ptr<int32_t>(),
        out_shippriorities.data_ptr<int32_t>(),
        out_revenues.data_ptr<double>(),
        out_count.data_ptr<int32_t>()
    );
    
    cudaDeviceSynchronize();
    
    int32_t actual_count = out_count.item<int32_t>();
    
    // Return vector of tensors: (orderkeys, revenues, orderdates, shippriorities)
    std::vector<torch::Tensor> result = {
        out_orderkeys.slice(0, 0, actual_count),
        out_revenues.slice(0, 0, actual_count),
        out_orderdates.slice(0, 0, actual_count),
        out_shippriorities.slice(0, 0, actual_count)
    };
    
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q3_filter_launch", &q3_filter_launch, "TPC-H Q3 filter + compress (CUDA)");
}
'''

def _load_cuda():
    """Load CUDA extension at module import time."""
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
    Core aggregation for TPC-H Q3 using CUDA kernel.
    
    The CUDA kernel fuses filter + project (revenue calculation) + compress into one pass.
    Falls back to PyTorch for grouping/deduplication and sorting (done on compacted result).
    
    Args:
        l_orderkey: int64 order keys
        l_extendedprice: float64 extended prices
        l_discount: float64 discounts
        l_shipdate_days: int32 shipdate (epoch days)
        o_orderdate_days: int32 order date (epoch days)
        o_shippriority: int32 priority
        shipdate_lo_days: int32 lower bound (exclusive) for shipdate
        orderdate_hi_days: int32 upper bound (exclusive) for orderdate
        top_n: number of top results
    
    Returns:
        (l_orderkey, revenue, o_orderdate, o_shippriority) tensors for top N rows
    """
    # Ensure all tensors are on GPU and contiguous
    if not l_orderkey.is_cuda():
        l_orderkey = l_orderkey.cuda()
    l_orderkey = l_orderkey.contiguous()
    
    if not l_extendedprice.is_cuda():
        l_extendedprice = l_extendedprice.cuda()
    l_extendedprice = l_extendedprice.contiguous()
    
    if not l_discount.is_cuda():
        l_discount = l_discount.cuda()
    l_discount = l_discount.contiguous()
    
    if not l_shipdate_days.is_cuda():
        l_shipdate_days = l_shipdate_days.cuda()
    l_shipdate_days = l_shipdate_days.contiguous()
    
    if not o_orderdate_days.is_cuda():
        o_orderdate_days = o_orderdate_days.cuda()
    o_orderdate_days = o_orderdate_days.contiguous()
    
    if not o_shippriority.is_cuda():
        o_shippriority = o_shippriority.cuda()
    o_shippriority = o_shippriority.contiguous()
    
    # Call CUDA filter kernel
    filtered_list = _EXT.q3_filter_launch(
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days,
        o_orderdate_days, o_shippriority,
        int(shipdate_lo_days), int(orderdate_hi_days)
    )
    
    lk_filtered = filtered_list[0]
    rev_filtered = filtered_list[1]
    od_filtered = filtered_list[2]
    sp_filtered = filtered_list[3]
    
    # Group by (l_orderkey, o_orderdate, o_shippriority) and aggregate
    keys = torch.stack([
        lk_filtered.to(torch.int64),
        od_filtered.to(torch.int64),
        sp_filtered.to(torch.int64)
    ], dim=1)
    
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    
    revenue_sum = torch.zeros(unique_keys.shape[0], dtype=rev_filtered.dtype, device=rev_filtered.device)
    revenue_sum.scatter_add_(0, inverse, rev_filtered)
    
    u_lk = unique_keys[:, 0].to(torch.int64)
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)
    
    # Sort: primary by revenue DESC, secondary by o_orderdate ASC
    n = unique_keys.shape[0]
    k = min(top_n, n)
    
    # Sort by secondary key first (stable)
    idx_sec = torch.argsort(u_od, stable=True)
    rev_s = revenue_sum[idx_sec]
    lk_s = u_lk[idx_sec]
    od_s = u_od[idx_sec]
    sp_s = u_sp[idx_sec]
    
    # Then sort by primary key (stable, descending)
    idx_pri = torch.argsort(rev_s, descending=True, stable=True)
    rev_sorted = rev_s[idx_pri][:k]
    lk_sorted = lk_s[idx_pri][:k]
    od_sorted = od_s[idx_pri][:k]
    sp_sorted = sp_s[idx_pri][:k]
    
    return lk_sorted, rev_sorted, od_sorted, sp_sorted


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
    
    Description: TPC-H Q3 - Shipping Priority.
        - cuDF: joins customer→orders→lineitem on keys
        - CUDA: fused kernel filters & compresses rows in one pass
        - PyTorch: grouping/dedup, sort on compacted result
        This reduces HBM traffic by filtering in GPU kernel instead of eagerly.
    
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
