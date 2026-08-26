import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>

#define BLOCK_SIZE 256
#define HASH_TABLE_SIZE 1024

__global__ void q18_hash_agg_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    int64_t n_elements,
    int64_t* __restrict__ hash_keys,
    double* __restrict__ hash_sums,
    int64_t* __restrict__ hash_count
) {
    __shared__ int64_t s_keys[HASH_TABLE_SIZE];
    __shared__ double s_sums[HASH_TABLE_SIZE];
    
    int tid = threadIdx.x;
    if (tid < HASH_TABLE_SIZE) {
        s_keys[tid] = -1;
        s_sums[tid] = 0.0;
    }
    __syncthreads();
    
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;
    if (idx >= n_elements) return;
    
    int64_t key = orderkey_ptr[idx];
    double qty = quantity_ptr[idx];
    
    // Hash table insertion with linear probing
    int slot = (int)(((uint64_t)key * 2654435761U) % HASH_TABLE_SIZE);
    for (int i = 0; i < HASH_TABLE_SIZE; i++) {
        int probe = (slot + i) % HASH_TABLE_SIZE;
        int64_t existing = s_keys[probe];
        if (existing == -1) {
            if (atomicCAS((unsigned long long*)&s_keys[probe], (unsigned long long)-1, (unsigned long long)key) == (unsigned long long)-1) {
                atomicAdd(&s_sums[probe], qty);
                break;
            }
        } else if (existing == key) {
            atomicAdd(&s_sums[probe], qty);
            break;
        }
    }
    
    __syncthreads();
    
    // Flush to global memory - each block writes its own hash table entries
    if (tid < HASH_TABLE_SIZE && s_keys[tid] != -1) {
        int pos = (int)atomicAdd((unsigned long long*)hash_count, (unsigned long long)1);
        hash_keys[pos] = s_keys[tid];
        hash_sums[pos] = s_sums[tid];
    }
}

__global__ void q18_global_reduce_kernel(
    const int64_t* __restrict__ partial_keys,
    const double* __restrict__ partial_sums,
    int64_t num_partials,
    int64_t* __restrict__ result_keys,
    double* __restrict__ result_sums,
    int64_t* __restrict__ result_count
) {
    __shared__ int64_t s_keys[HASH_TABLE_SIZE];
    __shared__ double s_sums[HASH_TABLE_SIZE];
    
    int tid = threadIdx.x;
    if (tid < HASH_TABLE_SIZE) {
        s_keys[tid] = -1;
        s_sums[tid] = 0.0;
    }
    __syncthreads();
    
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + tid; i < num_partials; i += blockDim.x * gridDim.x) {
        int64_t key = partial_keys[i];
        double val = partial_sums[i];
        
        int slot = (int)(((uint64_t)key * 2654435761U) % HASH_TABLE_SIZE);
        for (int j = 0; j < HASH_TABLE_SIZE; j++) {
            int probe = (slot + j) % HASH_TABLE_SIZE;
            int64_t existing = s_keys[probe];
            if (existing == -1) {
                if (atomicCAS((unsigned long long*)&s_keys[probe], (unsigned long long)-1, (unsigned long long)key) == (unsigned long long)-1) {
                    atomicAdd(&s_sums[probe], val);
                    break;
                }
            } else if (existing == key) {
                atomicAdd(&s_sums[probe], val);
                break;
            }
        }
    }
    
    __syncthreads();
    
    if (tid < HASH_TABLE_SIZE && s_keys[tid] != -1) {
        int pos = (int)atomicAdd((unsigned long long*)result_count, (unsigned long long)1);
        result_keys[pos] = s_keys[tid];
        result_sums[pos] = s_sums[tid];
    }
}

__global__ void q18_filter_kernel(
    const int64_t* __restrict__ keys_ptr,
    const double* __restrict__ sums_ptr,
    int64_t n_elements,
    double threshold,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_count
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    
    if (sums_ptr[idx] > threshold) {
        int pos = (int)atomicAdd((unsigned long long*)out_count, (unsigned long long)1);
        out_keys[pos] = keys_ptr[idx];
        out_sums[pos] = sums_ptr[idx];
    }
}

int64_t launch_q18(
    torch::Tensor orderkey,
    torch::Tensor quantity,
    double threshold,
    torch::Tensor out_keys,
    torch::Tensor out_sums
) {
    TORCH_CHECK(orderkey.is_cuda() && quantity.is_cuda());
    TORCH_CHECK(orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64);
    
    int64_t n = orderkey.numel();
    
    // First pass: each block produces a hash table
    int blocks1 = min((int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE), 4096);
    int64_t max_partials = (int64_t)blocks1 * HASH_TABLE_SIZE;
    
    auto partial_keys = torch::zeros({max_partials}, orderkey.options());
    auto partial_sums = torch::zeros({max_partials}, quantity.options());
    auto partial_count = torch::zeros({1}, orderkey.options().dtype(torch::kInt64));
    
    q18_hash_agg_kernel<<<blocks1, BLOCK_SIZE>>>(
        orderkey.data_ptr<int64_t>(),
        quantity.data_ptr<double>(),
        n,
        partial_keys.data_ptr<int64_t>(),
        partial_sums.data_ptr<double>(),
        partial_count.data_ptr<int64_t>()
    );
    
    cudaDeviceSynchronize();
    
    int64_t num_partials;
    cudaMemcpy(&num_partials, partial_count.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost);
    
    if (num_partials == 0) {
        out_keys.resize_({0});
        out_sums.resize_({0});
        return 0;
    }
    
    // Second pass: global reduction
    int blocks2 = min((int)((num_partials + BLOCK_SIZE - 1) / BLOCK_SIZE), 4096);
    auto global_count = torch::zeros({1}, orderkey.options().dtype(torch::kInt64));
    int64_t max_global = min(num_partials * 2, max_partials);
    
    q18_global_reduce_kernel<<<blocks2, BLOCK_SIZE>>>(
        partial_keys.data_ptr<int64_t>(),
        partial_sums.data_ptr<double>(),
        num_partials,
        partial_keys.data_ptr<int64_t>(),  // reuse partial buffers
        partial_sums.data_ptr<double>(),
        global_count.data_ptr<int64_t>()
    );
    
    cudaDeviceSynchronize();
    
    int64_t num_global;
    cudaMemcpy(&num_global, global_count.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost);
    
    // Third pass: filter by threshold
    int blocks3 = min((int)((num_global + BLOCK_SIZE - 1) / BLOCK_SIZE), 4096);
    auto filter_count = torch::zeros({1}, orderkey.options().dtype(torch::kInt64));
    
    out_keys.resize_({num_global});
    out_sums.resize_({num_global});
    
    q18_filter_kernel<<<blocks3, BLOCK_SIZE>>>(
        partial_keys.data_ptr<int64_t>(),
        partial_sums.data_ptr<double>(),
        num_global,
        threshold,
        out_keys.data_ptr<int64_t>(),
        out_sums.data_ptr<double>(),
        filter_count.data_ptr<int64_t>()
    );
    
    cudaDeviceSynchronize();
    
    int64_t final_count;
    cudaMemcpy(&final_count, filter_count.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost);
    
    return final_count;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_q18", &launch_q18, "TPC-H Q18 group-by and filter (CUDA)");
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
        name="q18_cuda_ext_v4",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr"],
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
    GPU-accelerated group-by aggregation and filtering using CUDA kernels.
    
    1. hash_agg_kernel: per-block hash table aggregation on lineitem data
    2. global_reduce_kernel: merge per-block results into global hash table
    3. filter_kernel: select groups with sum > threshold
    
    Returns (big_keys, big_sums, all_unique_keys) matching reference semantics.
    """
    big_keys_out = torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
    big_sums_out = torch.empty(0, dtype=torch.float64, device=l_quantity.device)
    
    final_count = _EXT.launch_q18(
        l_orderkey.contiguous(),
        l_quantity.contiguous(),
        float(qty_threshold),
        big_keys_out,
        big_sums_out
    )
    
    if final_count > 0:
        big_keys = big_keys_out[:final_count].clone()
        big_sums = big_sums_out[:final_count].clone()
    else:
        big_keys = torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
        big_sums = torch.empty(0, dtype=torch.float64, device=l_quantity.device)
    
    # Return sorted for deterministic results matching reference
    if big_keys.numel() > 0:
        # Use CPU sort for simplicity and correctness
        keys_cpu = big_keys.cpu()
        sums_cpu = big_sums.cpu()
        
        sorted_idx = torch.argsort(keys_cpu)
        big_keys = keys_cpu[sorted_idx].to(l_orderkey.device)
        big_sums = sums_cpu[sorted_idx].to(l_quantity.device)
    
    return big_keys, big_sums, big_keys.clone()

def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100
) -> cudf.DataFrame:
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
    
    Pipeline:
    - CUDA: fused hash-based group-by aggregation + threshold filtering
    - cuDF: joins, sorting, string handling
    
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    
    # Move lineitem data to GPU tensors
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64
    ).cuda()
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    ).cuda()
    
    # Run fused CUDA aggregation and filtering
    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold)
    )
    
    # Build cuDF DataFrame of qualifying order keys
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t.cpu()),
        "sum_qty": cudf.Series(big_sums_t.cpu()),
    })
    
    # Semi-join orders with big order keys
    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
    
    # Join with customer
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )
    
    # Sort and limit
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)
    
    # Build final result with correct column types
    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
