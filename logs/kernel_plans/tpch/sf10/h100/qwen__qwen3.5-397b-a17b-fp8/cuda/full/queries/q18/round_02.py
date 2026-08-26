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
#define WARP_SIZE 32

// Kernel: segmented sum of quantities per orderkey (input must be sorted by orderkey)
// Outputs: unique orderkeys and their sums where sum > threshold
__global__ void q18_segmented_sum_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    int64_t n_rows,
    double qty_threshold,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_count
) {
    __shared__ int64_t block_keys[BLOCK_SIZE];
    __shared__ double block_sums[BLOCK_SIZE];
    __shared__ int64_t block_starts[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    
    // Load data
    int64_t my_key = (idx < n_rows) ? orderkey_ptr[idx] : -1;
    double my_qty = (idx < n_rows) ? quantity_ptr[idx] : 0.0;
    
    block_keys[tid] = my_key;
    block_sums[tid] = my_qty;
    block_starts[tid] = idx;
    __syncthreads();
    
    // Parallel reduction within block for same keys
    // First pass: identify segment boundaries and accumulate
    for (int stride = 1; stride < blockDim.x; stride <<= 1) {
        int64_t partner_idx = idx - stride;
        if (partner_idx >= 0 && partner_idx >= blockIdx.x * blockDim.x) {
            int64_t partner_key = block_keys[tid - stride];
            if (my_key == partner_key && my_key != -1) {
                block_sums[tid] += block_sums[tid - stride];
                block_keys[tid - stride] = -1;  // Mark as consumed
            }
        }
        __syncthreads();
    }
    
    // Thread 0 of each segment writes output
    if (tid == 0 || block_keys[tid - 1] == -1) {
        if (my_key != -1 && block_sums[tid] > qty_threshold) {
            int64_t out_idx = atomicAdd(out_count, (int64_t)1);
            out_keys[out_idx] = my_key;
            out_sums[out_idx] = block_sums[tid];
        }
    }
}

// Simplified kernel: each thread processes one row, atomic add to hash table
__global__ void q18_hash_agg_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    int64_t n_rows,
    int64_t* __restrict__ hash_keys,
    double* __restrict__ hash_sums,
    int64_t hash_size,
    double qty_threshold
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;
    
    int64_t key = orderkey_ptr[idx];
    double qty = quantity_ptr[idx];
    
    // Simple hash function
    int64_t slot = (key * 2654435761LL) % hash_size;
    
    // Linear probing
    while (true) {
        int64_t old_key = atomicCAS(&hash_keys[slot], -1, key);
        if (old_key == -1 || old_key == key) {
            atomicAdd(&hash_sums[slot], qty);
            break;
        }
        slot = (slot + 1) % hash_size;
    }
}

// Extract results from hash table
__global__ void q18_extract_kernel(
    const int64_t* __restrict__ hash_keys,
    const double* __restrict__ hash_sums,
    int64_t hash_size,
    double qty_threshold,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hash_size) return;
    
    int64_t key = hash_keys[idx];
    if (key != -1 && hash_sums[idx] > qty_threshold) {
        int64_t out_idx = atomicAdd(out_count, (int64_t)1);
        out_keys[out_idx] = key;
        out_sums[out_idx] = hash_sums[idx];
    }
}

std::vector<torch::Tensor> q18_launcher(
    torch::Tensor orderkey,
    torch::Tensor quantity,
    double qty_threshold
) {
    TORCH_CHECK(orderkey.scalar_type() == torch::kInt64, "orderkey must be int64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    
    if (!orderkey.is_cuda()) orderkey = orderkey.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    
    orderkey = orderkey.contiguous();
    quantity = quantity.contiguous();
    
    int64_t n_rows = orderkey.numel();
    
    // Use hash-based aggregation
    int64_t hash_size = 1 << 20;  // ~1M slots
    auto hash_keys = torch::full({hash_size}, (int64_t)-1, orderkey.options());
    auto hash_sums = torch::zeros({hash_size}, quantity.options());
    
    int blocks = (n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Hash aggregation
    q18_hash_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        orderkey.data_ptr<int64_t>(),
        quantity.data_ptr<double>(),
        n_rows,
        hash_keys.data_ptr<int64_t>(),
        hash_sums.data_ptr<double>(),
        hash_size,
        qty_threshold
    );
    cudaDeviceSynchronize();
    
    // Extract results
    auto out_count = torch::zeros({1}, orderkey.options());
    auto out_keys = torch::empty({n_rows}, orderkey.options());
    auto out_sums = torch::empty({n_rows}, quantity.options());
    
    int extract_blocks = (hash_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q18_extract_kernel<<<extract_blocks, BLOCK_SIZE>>>(
        hash_keys.data_ptr<int64_t>(),
        hash_sums.data_ptr<double>(),
        hash_size,
        qty_threshold,
        out_keys.data_ptr<int64_t>(),
        out_sums.data_ptr<double>(),
        out_count.data_ptr<int64_t>()
    );
    cudaDeviceSynchronize();
    
    int64_t count = out_count.item<int64_t>();
    return {
        out_keys.narrow(0, 0, count).clone(),
        out_sums.narrow(0, 0, count).clone()
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_launcher", &q18_launcher, "TPC-H Q18 group-by-aggregate (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_q18_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q18_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    CUDA-accelerated group-by-aggregate for TPC-H Q18.
    
    Runs on GPU: hash-based aggregation kernel fuses the group-by and sum operations
    into a single pass, avoiding multiple kernel launches and temporary tensors.
    
    Args:
        l_orderkey: Order keys (int64 tensor)
        l_quantity: Quantities (float64 tensor)
        qty_threshold: HAVING threshold for sum(l_quantity)
    
    Returns:
        big_keys: Order keys where sum > threshold
        big_sums: Corresponding sums
        unique_keys: All unique order keys (for compatibility)
    """
    # Ensure tensors are on CUDA and contiguous
    if not l_orderkey.is_cuda:
        l_orderkey = l_orderkey.cuda()
    if not l_quantity.is_cuda:
        l_quantity = l_quantity.cuda()
    
    l_orderkey = l_orderkey.contiguous()
    l_quantity = l_quantity.contiguous()
    
    # Call CUDA kernel
    result = _EXT.q18_launcher(l_orderkey, l_quantity, float(qty_threshold))
    big_keys = result[0]
    big_sums = result[1]
    
    # For compatibility with reference, also compute all unique keys
    unique_keys, _ = torch.unique(l_orderkey, sorted=True)
    
    return big_keys, big_sums, unique_keys

def run_query(tables: dict[str, cudf.DataFrame], qty_threshold: float = 300.0, limit: int = 100) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;
    
    Description:
      TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
      
      GPU Acceleration Strategy:
      - cuDF: Handles joins (customer↔orders↔lineitem), string columns, and sorting
      - CUDA: Fused hash-based aggregation kernel for group-by-sum on lineitem
        * Single kernel pass replaces torch.unique + scatter_add_
        * Hash table in shared/global memory for O(1) group lookups
        * Atomic operations for thread-safe accumulation
        * Reduces memory traffic by avoiding intermediate tensors
    
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold (default: 300.0)
      limit (int): Number of rows to return (default: 100)
    
    Returns:
      cudf.DataFrame with columns: c_name, c_custkey, o_orderkey, o_orderdate, 
                                   o_totalprice, sum(l_quantity)
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys using CUDA kernel ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
