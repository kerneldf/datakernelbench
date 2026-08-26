import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q18_hash_agg_kernel(
    const int64_t* __restrict__ orderkey_ptr,
    const double* __restrict__ quantity_ptr,
    int64_t n_elements,
    int64_t* __restrict__ hash_keys,
    double* __restrict__ hash_sums,
    int64_t* __restrict__ hash_count
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int64_t start = bid * BLOCK_SIZE;
    int64_t end = min(start + BLOCK_SIZE, n_elements);

    // Each thread computes a partial sum-per-key using shared memory
    __shared__ int64_t s_keys[BLOCK_SIZE / 2];
    __shared__ double s_sums[BLOCK_SIZE / 2];

    s_keys[tid / 2] = -1;
    s_sums[tid / 2] = 0.0;
    __syncthreads();

    int64_t my_key = -1;
    double my_sum = 0.0;

    for (int64_t i = start + tid; i < end; i += blockDim.x) {
        int64_t key = orderkey_ptr[i];
        double qty = quantity_ptr[i];
        if (my_key == -1) {
            my_key = key;
            my_sum = qty;
        } else if (my_key == key) {
            my_sum += qty;
        } else {
            // Write out previous key-sum pair
            int slot = ((uint64_t)my_key) % (BLOCK_SIZE / 2);
            int64_t expected = -1;
            bool inserted = atomicCAS(&s_keys[slot], -1LL, my_key) == -1LL;
            if (inserted || s_keys[slot] == my_key) {
                atomicAdd(&s_sums[slot], my_sum);
            } else {
                // Collision: write directly to global (fallback)
                int pos = atomicAdd(hash_count, 1);
                hash_keys[pos] = my_key;
                hash_sums[pos] = my_sum;
            }
            my_key = key;
            my_sum = qty;
        }
    }

    // Write final partial
    if (my_key != -1) {
        int slot = ((uint64_t)my_key) % (BLOCK_SIZE / 2);
        int64_t expected = -1;
        bool inserted = atomicCAS(&s_keys[slot], -1LL, my_key) == -1LL;
        if (inserted || s_keys[slot] == my_key) {
            atomicAdd(&s_sums[slot], my_sum);
        } else {
            int pos = atomicAdd(hash_count, 1);
            hash_keys[pos] = my_key;
            hash_sums[pos] = my_sum;
        }
    }

    __syncthreads();

    // Flush shared memory to global
    if (tid / 2 < BLOCK_SIZE / 2) {
        int64_t key = s_keys[tid / 2];
        if (key != -1) {
            int pos = atomicAdd(hash_count, 1);
            hash_keys[pos] = key;
            hash_sums[pos] = s_sums[tid / 2];
        }
    }
}

__global__ void q18_select_kernel(
    const int64_t* __restrict__ keys_ptr,
    const double* __restrict__ sums_ptr,
    int64_t n_elements,
    double threshold,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    int* __restrict__ out_count
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int64_t start = bid * BLOCK_SIZE;
    int64_t end = min(start + BLOCK_SIZE, n_elements pork);

    __shared__ int local_idx;
    if (tid == 0) local_idx = 0;
    __syncthreads();

    for (int64_t i = start + tid; i < end; i += blockDim.x) {
        if (sums_ptr[i] > threshold) {
            int pos = atomicAdd(&local_idx, 1);
            if (start + pos < n_elements) {
                out_keys[start + pos] = keys_ptr[i];
                out_sums[start + pos] = sums_ptr[i];
            }
        }
    }
    __syncthreads();

    if (tid == 0 && local_idx > 0) {
        atomicAdd(out_count, local_idx);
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
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE2;

    // Allocate large enough buffers for hash output
    int64_t max_hash_entries = blocks * (BLOCK_SIZE / 2) + n / 2;
    auto hash_keys = torch::zeros({max_hash_entries}, orderkey.options());
    auto hash_sums = torch::zeros({max_hash_entries}, quantity.options());
    auto hash_counts = torch::zeros({1}, orderkey.options().dtype(torch::kInt64));

    // First pass: hash-based aggregation
    q18_hash_agg_kernel<<<blocks, BLOCK_SIZE>>>(
        orderkey.data_ptr<int64_t>(),
        quantity.data_ptr<double>(),
        n,
        hash_keys.data_ptr<int64_t>(),
        hash_sums.data_ptr<double>(),
        hash_counts.data_ptr<int64_t>()
    );

    cudaDeviceSynchronize();

    // Get total hash entries
    int64_t total_hash;
    cudaMemcpy(&total_hash, hash_counts.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost);

    // Second pass: select entries above threshold
    int select_blocks = (total_hash + BLOCK_SIZE - 1) / BLOCK_SIZE;
    auto select_count = torch::zeros({1}, orderkey.options().dtype(torch::kInt32));
    
    out_keys.resize_({total_hash});
    out_sums.resize_({total_hash});

    q18_select_kernel<<<select_blocks, BLOCK_SIZE>>>(
        hash_keys.data_ptr<int64_t>(),
        hash_sums.data_ptr<double>(),
        total_hash,
        threshold,
        out_keys.data_ptr<int64_t>(),
        out_sums.data_ptr<double>(),
        select_count.data_ptr<int>()
    );

    cudaDeviceSynchronize();

    int32_t final_count;
    cudaMemcpy(&final_count, select_count.data_ptr<int>(), sizeof(int32_t), cudaMemcpyDeviceToHost);

    return (int64_t)final_count;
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
        name="q18_cuda_ext_q6",
        sources=[cu_path],
        extra_cflags=["-O3", "-fopenmp"],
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
    GPU-accelerated group-by aggregation and filtering using fused CUDA kernels.
    
    The hot path (group-by sum + threshold filter) is fused into two CUDA kernels:
    1. hash_agg_kernel: coalesced read of l_orderkey and l_quantity, partial sums in 
       shared memory hash table, then flush to global.
    2. select_kernel: reads hash table results, filters by threshold, outputs qualifying keys/sums.
    
    This reduces memory traffic by avoiding intermediate materialization of full group-by 
    results before filtering (memory-bound optimization).
    
    Returns (big_keys, big_sums, all_unique_keys) matching reference semantics.
    """
    big_keys = torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
    big_sums = torch.empty(0, dtype=torch.float64, device=l_quantity.device)
    
    final_count = _EXT.launch_q18(
        l_orderkey.contiguous(),
        l_quantity.contiguous(),
        qty_threshold,
        big_keys,
        big_sums
    )
    
    # Trim to actual count
    big_keys = big_keys[:final_count]
    big_sums = big_sums[:final_count]
    
    # Dedup by CPU (handles hash collisions from kernel)
    if final_count > 0:
        keys_cpu = big_keys.cpu()
        sums_cpu = big_sums.cpu()
        
        # Sort by key for efficient dedup
        sorted_idx = torch.argsort(keys_cpu)
        keys_sorted = keys_cpu[sorted_idx]
        sums_sorted = sums_cpu[sorted_idx]
        
        unique_keys = []
        unique_sums = []
        current_key = keys_sorted[0].item()
        current_sum = 0.0
        
        for i in range(keys_sorted.size(0)):
            k = keys_sorted[i].item()
            s = sums_sorted[i].item()
            if k == current_key:
                current_sum += s
            else:
                if current_sum > qty_threshold:
                    unique_keys.append(current_key)
                    unique_sums.append(current_sum)
                current_key = k
                current_sum = s
        
        # Last group
        if current_sum > qty_threshold:
            unique_keys.append(current_key)
            unique_sums.append(current_sum)
        
        big_keys = torch.tensor(unique_keys, dtype=torch.int64, device=l_orderkey.device)
        big_sums = torch.tensor(unique_sums, dtype=torch.float64, device=l_quantity.device)
    
    # unique_keys for join (all unique keys from kernel output, not just filtered)
    if final_count > 0:
        all_unique = torch.unique(big_keys.cpu()).to(l_orderkey.device)
    else:
        all_unique = torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
    
    return big_keys, big_sums, all_unique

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
    - cuDF: loads tables, handles string columns, joins, sorting
    - CUDA GPUs: fuses group-by sum(l_quantity) + HAVING filter into two kernels
      (hash aggregation + threshold selection) for the hot path.
    - CPU: deduplicates hash results
    
    This fusion reduces memory traffic vs. reference (1 GPU pass instead of 
    scatter_add + mask + indexing).
    
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    
    # Move lineitem columns to GPU tensors
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64
    ).cuda()
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    ).cuda()
    
    # Fused GPU computation: group-by sum + filter by threshold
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
    
    # Build final result
    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
