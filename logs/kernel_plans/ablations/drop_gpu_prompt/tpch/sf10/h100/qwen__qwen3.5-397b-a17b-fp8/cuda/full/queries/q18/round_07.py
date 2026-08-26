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

#define HASH_SIZE 1048576  // 2^20 buckets
#define BLOCK_SIZE 256

// Simple hash function for int64
__device__ __forceinline__ uint32_t hash_key(int64_t key) {
    uint64_t h = (uint64_t)key;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return (uint32_t)(h & (HASH_SIZE - 1));
}

__global__ void q18_aggregate_kernel(
    const int64_t* __restrict__ orderkey,
    const double* __restrict__ quantity,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_count,
    double threshold,
    int64_t n
) {
    // Shared memory for hash table (keys and sums)
    __shared__ int64_t hash_keys[HASH_SIZE];
    __shared__ double hash_sums[HASH_SIZE];
    
    // Initialize hash table (only first thread of each block)
    if (threadIdx.x == 0) {
        for (int i = threadIdx.x; i < HASH_SIZE; i += BLOCK_SIZE) {
            hash_keys[i] = -1;
            hash_sums[i] = 0.0;
        }
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    
    int64_t key = orderkey[idx];
    double qty = quantity[idx];
    
    // Hash insert with linear probing
    uint32_t pos = hash_key(key);
    while (true) {
        int64_t old = atomicCAS(&hash_keys[pos], -1, key);
        if (old == -1 || old == key) {
            // Successfully inserted or found existing
            atomicAdd(&hash_sums[pos], qty);
            break;
        }
        pos = (pos + 1) & (HASH_SIZE - 1);
    }
    __syncthreads();
    
    // Output results (only thread 0)
    if (threadIdx.x == 0) {
        int64_t count = 0;
        for (int i = 0; i < HASH_SIZE; i++) {
            if (hash_keys[i] != -1 && hash_sums[i] > threshold) {
                int64_t out_idx = atomicAdd(out_count, 1LL);
                out_keys[out_idx] = hash_keys[i];
                out_sums[out_idx] = hash_sums[i];
            }
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor> q18_aggregate(
    torch::Tensor orderkey,
    torch::Tensor quantity,
    double threshold
) {
    TORCH_CHECK(orderkey.is_cuda(), "orderkey must be CUDA");
    TORCH_CHECK(quantity.is_cuda(), "quantity must be CUDA");
    TORCH_CHECK(orderkey.scalar_type() == torch::kLong, "orderkey must be int64");
    TORCH_CHECK(quantity.scalar_type() == torch::kDouble, "quantity must be float64");
    TORCH_CHECK(orderkey.numel() == quantity.numel(), "input sizes must match");

    orderkey = orderkey.contiguous();
    quantity = quantity.contiguous();

    int64_t n = orderkey.numel();
    auto options = orderkey.options();
    auto dtype_sum = quantity.dtype();

    // Allocate hash table in global memory for output
    // Worst case: all unique keys pass threshold
    auto out_keys = torch::empty({n}, options);
    auto out_sums = torch::empty({n}, dtype_sum);
    auto out_count = torch::zeros({1}, options);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q18_aggregate_kernel<<<blocks, BLOCK_SIZE>>>(
        orderkey.data_ptr<int64_t>(),
        quantity.data_ptr<double>(),
        out_keys.data_ptr<int64_t>(),
        out_sums.data_ptr<double>(),
        out_count.data_ptr<int64_t>(),
        threshold,
        n
    );
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    // Get actual count
    int64_t count = out_count.item<int64_t>();
    
    // Slice to actual size
    out_keys = out_keys.narrow(0, 0, count);
    out_sums = out_sums.narrow(0, 0, count);
    
    // Make contiguous after slice
    out_keys = out_keys.contiguous();
    out_sums = out_sums.contiguous();
    
    return std::make_tuple(out_keys, out_sums);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_aggregate", &q18_aggregate, "TPC-H Q18 Aggregation (CUDA hash-based)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using a fused CUDA hash-based aggregation kernel.
    Filters orders whose summed quantity exceeds the threshold.
    Returns the unique big order keys and their sums.
    Runs on GPU with single kernel launch for aggregation + filter.
    """
    big_keys_t, big_sums_t = _EXT.q18_aggregate(l_orderkey, l_quantity, float(qty_threshold))
    return big_keys_t, big_sums_t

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
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
                 Uses fused CUDA hash-based aggregation kernel for lineitem (single pass, 
                 no sorting overhead). Joins and final sorting performed in cuDF.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in CUDA core ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Convert torch tensors to cudf Series directly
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
