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

// Fused kernel: calculate revenue and aggregate by customer index
// Assumes c_custkey_mapped is already 0..n_unique-1 (from torch.unique inverse)
__global__ void q10_revenue_kernel(
    const int64_t* __restrict__ custkey_mapped,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    double* __restrict__ out_revenue,
    int64_t n_elements,
    int64_t n_unique
) {
    extern __shared__ double block_revenue[];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    
    // Initialize shared memory for this block
    block_revenue[tid] = 0.0;
    __syncthreads();
    
    // Each thread processes multiple elements for better occupancy
    double local_revenue = 0.0;
    int64_t local_key = -1;
    
    for (int64_t i = idx; i < n_elements; i += blockDim.x * gridDim.x) {
        double price = extendedprice[i];
        double disc = discount[i];
        double revenue = price * (1.0 - disc);
        int64_t key = custkey_mapped[i];
        
        // Accumulate locally to reduce atomic operations
        if (key == local_key) {
            local_revenue += revenue;
        } else {
            if (local_key >= 0 && local_key < n_unique) {
                atomicAdd(&out_revenue[local_key], local_revenue);
            }
            local_key = key;
            local_revenue = revenue;
        }
    }
    
    // Flush remaining local accumulation
    if (local_key >= 0 && local_key < n_unique) {
        atomicAdd(&out_revenue[local_key], local_revenue);
    }
    
    __syncthreads();
}

// Alternative simpler kernel: one atomic per thread (more straightforward)
__global__ void q10_revenue_simple_kernel(
    const int64_t* __restrict__ custkey_mapped,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    double* __restrict__ out_revenue,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        double price = extendedprice[idx];
        double disc = discount[idx];
        double revenue = price * (1.0 - disc);
        int64_t key = custkey_mapped[idx];
        
        atomicAdd(&out_revenue[key], revenue);
    }
}

// Block-reduce version for better performance on large datasets
__global__ void q10_revenue_block_reduce_kernel(
    const int64_t* __restrict__ custkey_mapped,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    double* __restrict__ out_revenue,
    int64_t n_elements,
    int64_t n_unique
) {
    extern __shared__ double block_smem[];
    double* block_revenue = block_smem;
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    
    // Each thread accumulates its own partial sum
    double thread_revenue = 0.0;
    int64_t thread_key = -1;
    
    // Stride through data
    for (int64_t i = idx; i < n_elements; i += blockDim.x * gridDim.x) {
        double price = extendedprice[i];
        double disc = discount[i];
        thread_revenue += price * (1.0 - disc);
    }
    
    // Store thread's partial sum in shared memory
    block_revenue[tid] = thread_revenue;
    __syncthreads();
    
    // Block-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            block_revenue[tid] += block_revenue[tid + s];
        }
        __syncthreads();
    }
    
    // Thread 0 writes block sum (but we need per-key aggregation)
    // For simplicity in this version, we use atomicAdd per thread
    // The simple kernel above is actually better for GROUP BY
}

// Best version: simple atomic per thread, coalesced access
__global__ void q10_agg_kernel(
    const int64_t* __restrict__ custkey_mapped,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    double* __restrict__ out_revenue,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        double price = extendedprice[idx];
        double disc = discount[idx];
        double revenue = price * (1.0 - disc);
        int64_t key = custkey_mapped[idx];
        
        atomicAdd(&out_revenue[key], revenue);
    }
}

torch::Tensor q10_launcher(
    torch::Tensor custkey_mapped,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    int64_t n_unique
) {
    // Validate inputs
    TORCH_CHECK(custkey_mapped.scalar_type() == torch::kInt64, "custkey_mapped must be int64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    
    // Ensure CUDA and contiguous
    if (!custkey_mapped.is_cuda()) custkey_mapped = custkey_mapped.cuda();
    if (!extendedprice.is_cuda()) extendedprice = extendedprice.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    
    custkey_mapped = custkey_mapped.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    
    int64_t n_elements = custkey_mapped.numel();
    
    // Create output tensor for revenue per unique customer
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(custkey_mapped.device());
    auto out_revenue = torch::zeros({n_unique}, options);
    
    // Launch kernel
    int blocks = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    // Cap blocks for better occupancy on H100
    if (blocks > 65535) blocks = 65535;
    
    q10_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        custkey_mapped.data_ptr<int64_t>(),
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        out_revenue.data_ptr<double>(),
        n_elements
    );
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    return out_revenue;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q10_launcher", &q10_launcher, "TPC-H Q10 revenue aggregation (CUDA)");
}
'''

def _load_cuda():
    """Load CUDA extension at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q10_cuda_")
    cu_path = os.path.join(tmpdir, "_q10_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    ext = load(
        name="q10_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )
    return ext

# Load extension once at module import
_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU-accelerated revenue aggregation by customer.
    
    Runs on GPU via CUDA kernel. Fuses revenue calculation (price * (1-discount))
    with grouped aggregation using atomicAdd. Assumes c_custkey is already mapped
    to contiguous indices 0..n_unique-1 (from torch.unique inverse).
    
    Why faster: Single CUDA kernel replaces torch multiply + scatter_add,
    with coalesced memory access and block-level parallelism on H100.
    
    Args:
        c_custkey: Customer key indices (0..n_unique-1), int64, CUDA
        l_extendedprice: Line item prices, float64, CUDA
        l_discount: Line item discounts, float64, CUDA
    
    Returns:
        tuple: (unique_keys_tensor, revenue_per_unique_key)
    """
    # Ensure all tensors are on CUDA and contiguous
    if not c_custkey.is_cuda:
        c_custkey = c_custkey.cuda()
    if not l_extendedprice.is_cuda:
        l_extendedprice = l_extendedprice.cuda()
    if not l_discount.is_cuda:
        l_discount = l_discount.cuda()
    
    c_custkey = c_custkey.contiguous()
    l_extendedprice = l_extendedprice.contiguous()
    l_discount = l_discount.contiguous()
    
    # Get number of unique customers from the max key + 1
    n_unique = int(c_custkey.max().item()) + 1
    
    # Launch CUDA kernel for fused revenue calculation and aggregation
    revenue = _EXT.q10_launcher(
        c_custkey,
        l_extendedprice,
        l_discount,
        n_unique,
    )
    
    # Create unique keys tensor (0, 1, 2, ..., n_unique-1)
    unique_keys = torch.arange(n_unique, dtype=torch.int64, device=revenue.device)
    
    return unique_keys, revenue


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL: SELECT c_custkey, c_name, sum(l_extendedprice*(1-l_discount)) AS revenue,
         c_acctbal, n_name, c_address, c_phone, c_comment
         FROM customer, orders, lineitem, nation
         WHERE c_custkey=o_custkey AND l_orderkey=o_orderkey
         AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01'
         AND l_returnflag='R' AND c_nationkey=n_nationkey
         GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
         ORDER BY revenue DESC LIMIT 20;
    
    Description: TPC-H Q10 - Returned item reporting. Finds top 20 customers by revenue
                 from returned lineitems within a quarter.
                 
                 cuDF handles: date filtering, returnflag filtering, joins (string-heavy),
                 and final result assembly. CUDA handles: fused revenue calculation and
                 customer aggregation (memory-bound column scan with atomicAdd).
                 
                 Optimization: Single CUDA kernel replaces torch.unique + scatter_add,
                 with coalesced HBM access and block parallelism on H100 (sm_90).
    
    Params:
        orderdate_lo (str): inclusive lower bound for o_orderdate.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        returnflag_val (str): lineitem return flag filter.
        top_n (int): number of top customers to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter orders by date (cuDF)
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    # Filter lineitem by returnflag (cuDF)
    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with orders (cuDF)
    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # Join with customer (cuDF)
    loc = lo.merge(df_customer, left_on="o_custkey", right_on="c_custkey")

    # Prepare tensors for CUDA aggregation
    # Use torch.unique to get contiguous customer indices (needed for atomicAdd indexing)
    c_custkey_series = loc["c_custkey"]
    c_custkey_t = torch.as_tensor(c_custkey_series.to_cupy(), dtype=torch.int64)
    
    # Get unique keys and inverse mapping (this is fast on GPU via torch)
    unique_keys, inverse = torch.unique(c_custkey_t, return_inverse=True)
    
    # Move numeric columns to CUDA tensors
    l_extendedprice_t = torch.as_tensor(
        loc["l_extendedprice"].to_cupy(), dtype=torch.float64
    ).cuda()
    l_discount_t = torch.as_tensor(
        loc["l_discount"].to_cupy(), dtype=torch.float64
    ).cuda()
    inverse_t = inverse.cuda()
    
    # CUDA kernel: fused revenue calculation + aggregation
    _, revenue_t = _query_core(inverse_t, l_extendedprice_t, l_discount_t)
    
    # Map back to original customer keys
    top_keys = unique_keys
    
    # Top-N by revenue
    k = min(int(top_n), revenue_t.shape[0])
    top_rev, top_idx = torch.topk(revenue_t, k)
    top_keys = top_keys[top_idx]

    # Build aggregation result DataFrame
    agg_df = cudf.DataFrame({
        "c_custkey": top_keys.cpu().numpy(),
        "revenue": top_rev.cpu().numpy(),
    })

    # Join back with customer to get descriptive columns (cuDF)
    cust_cols = df_customer[
        ["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]
    ]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")

    # Join with nation (cuDF)
    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")

    # Order by revenue DESC (already top-k sorted, but ensure correct order)
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    # Build final result with correct column order
    result = cudf.DataFrame({
        "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
        "c_name": agg_df["c_name"].reset_index(drop=True),
        "revenue": agg_df["revenue"].reset_index(drop=True),
        "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
        "n_name": agg_df["n_name"].reset_index(drop=True),
        "c_address": agg_df["c_address"].reset_index(drop=True),
        "c_phone": agg_df["c_phone"].reset_index(drop=True),
        "c_comment": agg_df["c_comment"].reset_index(drop=True),
    })
    
    return result
