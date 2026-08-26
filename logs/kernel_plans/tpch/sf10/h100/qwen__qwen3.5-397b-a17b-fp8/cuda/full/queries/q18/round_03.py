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

// Hash-based aggregation kernel for Q18
// Uses unsigned long long for atomics (CUDA supports this)
__global__ void q18_hash_agg_kernel(
    const long long* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    long long n_rows,
    unsigned long long* __restrict__ hash_keys,
    double* __restrict__ hash_sums,
    unsigned long long hash_size,
    double qty_threshold
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows) return;
    
    long long key = orderkey_ptr[idx];
    double qty = quantity_ptr[idx];
    
    // Simple hash function
    unsigned long long slot = ((unsigned long long)key * 2654435761ULL) % hash_size;
    
    // Linear probing with unsigned long long atomics
    while (true) {
        unsigned long long key_ull = (unsigned long long)key;
        unsigned long long empty = ~0ULL;  // All bits set = empty
        unsigned long long old_key = atomicCAS(&hash_keys[slot], empty, key_ull);
        if (old_key == empty || old_key == key_ull) {
            atomicAdd(&hash_sums[slot], qty);
            break;
        }
        slot = (slot + 1) % hash_size;
    }
}

// Extract results from hash table where sum > threshold
__global__ void q18_extract_kernel(
    const unsigned long long* __restrict__ hash_keys,
    const double* __restrict__ hash_sums,
    unsigned long long hash_size,
    double qty_threshold,
    long long* __restrict__ out_keys,
    double* __restrict__ out_sums,
    unsigned long long* __restrict__ out_count
) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hash_size) return;
    
    unsigned long long key_ull = hash_keys[idx];
    unsigned long long empty = ~0ULL;
    if (key_ull != empty && hash_sums[idx] > qty_threshold) {
        unsigned long long out_idx = atomicAdd(out_count, 1ULL);
        out_keys[out_idx] = (long long)key_ull;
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
    
    long long n_rows = orderkey.numel();
    
    // Use hash-based aggregation with 2^20 slots (~1M)
    unsigned long long hash_size = 1ULL << 20;
    unsigned long long empty_key = ~0ULL;
    
    // Hash keys (use unsigned long long for atomicCAS compatibility)
    auto hash_keys = torch::full({(long long)hash_size}, empty_key, orderkey.options().dtype(torch::kInt64));
    auto hash_sums = torch::zeros({(long long)hash_size}, quantity.options());
    
    int blocks = (n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Hash aggregation
    q18_hash_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        orderkey.data_ptr<long long>(),
        quantity.data_ptr<double>(),
        n_rows,
        (unsigned long long*)hash_keys.data_ptr<long long>(),
        hash_sums.data_ptr<double>(),
        hash_size,
        qty_threshold
    );
    cudaDeviceSynchronize();
    
    // Extract results
    auto out_count = torch::zeros({1}, orderkey.options().dtype(torch::kInt64));
    auto out_keys = torch::empty({n_rows}, orderkey.options());
    auto out_sums = torch::empty({n_rows}, quantity.options());
    
    int extract_blocks = (hash_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q18_extract_kernel<<<extract_blocks, BLOCK_SIZE>>>(
        (unsigned long long*)hash_keys.data_ptr<long long>(),
        hash_sums.data_ptr<double>(),
        hash_size,
        qty_threshold,
        out_keys.data_ptr<long long>(),
        out_sums.data_ptr<double>(),
        (unsigned long long*)out_count.data_ptr<long long>()
    );
    cudaDeviceSynchronize();
    
    long long count = out_count.item<long long>();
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
        * Hash table in global memory for O(1) group lookups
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
