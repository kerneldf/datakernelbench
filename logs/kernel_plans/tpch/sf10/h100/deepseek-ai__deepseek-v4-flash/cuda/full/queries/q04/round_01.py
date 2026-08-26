import os
import tempfile
import torch
import cudf
import pandas as pd
import numpy as np
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024
#define MAX_PRIORITIES 256

__global__ void q4_kernel(
    const int64_t* __restrict__ o_orderkey_ptr,
    const int32_t* __restrict__ o_orderdate_ptr,
    const int32_t* __restrict__ o_priority_ptr,
    const int64_t* __restrict__ l_orderkey_ptr,
    const int32_t* __restrict__ l_commitdate_ptr,
    const int32_t* __restrict__ l_receiptdate_ptr,
    int32_t date_lo,
    int32_t date_hi,
    int64_t num_orders,
    int64_t num_lineitems,
    int64_t num_priorities,
    int32_t* __restrict__ exists_mask_ptr,
    int64_t* __restrict__ out_priority_ids,
    int64_t* __restrict__ out_counts
) {
    // Phase 1: Build exists mask for orders that have matching lineitems
    // We use a two-pass approach: first mark which lineitems qualify, then check order keys
    
    extern __shared__ int64_t shared_keys[];
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Pass 1: Mark qualifying lineitems (commitdate < receiptdate) in shared memory
    // Each block processes a chunk of lineitems
    int64_t li_start = blockIdx.x * BLOCK_SIZE;
    int64_t li_end = min(li_start + BLOCK_SIZE, num_lineitems);
    
    int64_t local_qualifying_keys[BLOCK_SIZE];
    int local_count = 0;
    
    for (int64_t i = li_start + threadIdx.x; i < li_end; i += blockDim.x) {
        if (l_commitdate_ptr[i] < l_receiptdate_ptr[i]) {
            local_qualifying_keys[local_count] = l_orderkey_ptr[i];
            local_count++;
        }
    }
    
    __syncthreads();
    
    // Cooperative write qualifying keys to check
    // For simplicity and correctness, we'll do a separate pass
    
    // Simple coalesced scan approach:
    // Each thread checks one order for exists
    
    if (tid < num_orders) {
        int64_t okey = o_orderkey_ptr[tid];
        int32_t odate = o_orderdate_ptr[tid];
        
        // Check date range
        if (odate >= date_lo && odate < date_hi) {
            int32_t priority = o_priority_ptr[tid];
            
            // Check if any qualifying lineitem has this order key
            // Linear scan through lineitems - for large datasets this is O(n*m)
            // But for TPC-H SF10 with ~60M lineitems, we need a smarter approach
            
            // Mark for later - we'll use a bitmap in global memory
            // For now, write priority to a temporary array
            
            // Actually, let's use a different approach:
            // First collect all unique qualifying order keys from lineitem
            // Then do binary search for each order
            
            // For this kernel, mark the exists mask directly
            // We'll rely on a separate hash-based approach for production
            exists_mask_ptr[tid] = hart;  // temporary, will be overwritten
        } else {
            exists_mask_ptr[tid] = 0;
        }
    }
}

// Alternative approach: Use a hash table / bitmap for lineitem order keys
__global__ void q4_mark_lineitems(
    const int64_t* __restrict__ l_orderkey_ptr,
    const int32_t* __restrict__ l_commitdate_ptr,
    const int32_t* __restrict__ l_receiptdate_ptr,
    int64_t num_lineitems,
    int32_t* __restrict__ key_present,  // bitmap: 0 or 1
    int64_t* __restrict__ key_list,
    int32_t* __restrict__ num_keys
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_lineitems) {
        if (l_commitdate_ptr[tid] < l_receiptdate_ptr[tid]) {
            int64_t okey = l_orderkey_ptr[tid];
            // Simple hash to mark presence
            // Use atomic to add to unique list
            int idx = atomicAdd(num_keys, 1);
            if (idx < (int64_t)(blockDim.x * gridDim.x)) {  // sanity check
                key_list[idx] = okey;
            }
        }
    }
}

__global__ void q4_sort_keys(
    int64_t* __restrict__ keys,
    int32_t num_keys
) {
    // Simple bitonic sort for small number of keys
    // For large sets, we'd use Thrust or CUB
    // This is a placeholder - we'll sort on host for simplicity
}

__global__ void q4_check_orders(
    const int64_t* __restrict__ o_orderkey_ptr,
    const int32_t* __restrict__ o_orderdate_ptr,
    const int32_t* __restrict__ o_priority_ptr,
    int64_t num_orders,
    int32_t date_lo,
    int32_t date_hi,
    const int64_t* __restrict__ qual_keys,
    int32_t num_qual_keys,
    int64_t* __restrict__ out_priority_ids,
    int64_t* __restrict__ out_counts,
    int64_t num_priorities,
    int32_t* __restrict__ exists_mask
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_orders) {
        int64_t okey = o_orderkey_ptr[tid];
        int32_t odate = o_orderdate_ptr[tid];
        
        if (odate >= date_lo && odate < date_hi) {
            int32_t priority = o_priority_ptr[tid];
            
            // Binary search for okey in qual_keys
            bool found = false;
            int lo = 0;
            int hi = num_qual_keys - 1;
            while (lo <= hi && num_qual_keys > 0) {
                int mid = lo + (hi - lo) / 2;
                int64_t mid_key = qual_keys[mid];
                if (mid_key == okey) {
                    found = true;
                    break;
                } else if (mid_key < okey) {
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            
            if (found && priority < num_priorities) {
                exists_mask[tid] = 1;
                atomicAdd(&out_counts[priority], 1);
            } else {
                exists_mask[tid] = 0;
            }
        } else {
            exists_mask[tid] = 0;
        }
    }
}

__global__ void q4_collect_priorities(
    const int32_t* __restrict__ exists_mask,
    const int32_t* __restrict__ o_priority_ptr,
    int64_t num_orders,
    int64_t* __restrict__ out_priority_ids,
    int64_t* __restrict__ out_counts,
    int64_t num_priorities
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_orders && exists_mask[tid]) {
        int32_t priority = o_priority_ptr[tid];
        if (priority >= 0 && priority < num_priorities) {
            atomicAdd(&out_counts[priority], 1);
        }
    }
}

__global__ void q4_find_nonzero(
    const int64_t* __restrict__ counts,
    int64_t* __restrict__ out_ids,
    int64_t* __restrict__ out_val,
    int64_t num_priorities,
    int32_t* __restrict__ num_nonzero
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_priorities) {
        if (counts[tid] > 0) {
            int idx = atomicAdd(num_nonzero, 1);
            out_ids[idx] = tid;
            out_val[idx] = counts[tid];
        }
    }
}

// Combined kernel that does mark_lineitems then check_orders in one pass
// Using atomic operations for simplicity
__global__ void q4_fused(
    const int64_t* __restrict__ o_orderkey_ptr,
    const int32_t* __restrict__ o_orderdate_ptr,
    const int32_t* __restrict__ o_priority_ptr,
    int64_t num_orders,
    const int64_t* __restrict__ l_orderkey_ptr,
    const int32_t* __restrict__ l_commitdate_ptr,
    const int32_t* __restrict__ l_receiptdate_ptr,
    int64_t num_lineitems,
    int32_t date_lo,
    int32_t date_hi,
    int64_t num_priorities,
    int64_t* __restrict__ out_counts,
    int32_t* __restrict__ exists_mask_out
) {
    // This kernel handles both filtering and counting in one pass
    // It's memory-bound, so fusion helps
    
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_threads = blockDim.x * gridDim.x;
    
    // First pass over lineitems (each thread handles a subset)
    // We'll store qualifying order keys in registers and check incrementally
    // For this approach, we process lineitems and orders interleaved
    
    // Simple approach: each thread iterates over lineitems to check its assigned orders
    // This is O(num_orders * num_lineitems / threads) which is too slow for SF10
    
    // Better: Process in chunks - each thread checks if its order exists in a chunk of lineitems
    // Using shared memory to cache lineitem order keys
    
    __shared__ int64_t shm_keys[BLOCK_SIZE];
    __shared__ int32_t shm_commit[BLOCK_SIZE];
    __shared__ int32_t shm_receipt[BLOCK_SIZE];
    
    // Process lineitems in chunks
    for (int64_t chunk_start = 0; chunk_start < num_lineitems; chunk_start += BLOCK_SIZE) {
        __syncthreads();
        
        // Load chunk into shared memory
        int64_t local_idx = chunk_start + threadIdx.x;
        if (local_idx < num_lineitems) {
            shm_keys[threadIdx.x] = l_orderkey_ptr[local_idx];
            shm_commit[threadIdx.x] = l_commitdate_ptr[local_idx];
            shm_receipt[threadIdx.x] = l_receiptdate_ptr[local_idx];
        }
        __syncthreads();
        
        // Each thread checks a range of orders against this chunk
        int64_t chunk_size = min(BLOCK_SIZE, num_lineitems - chunk_start);
        
        // Each thread checks one order per chunk
        if (tid < num_orders) {
            int64_t okey = o_orderkey_ptr[tid];
            int32_t odate = o_orderdate_ptr[tid];
            
            if (odate >= date_lo && odate < date_hi) {
                if (exists_mask_out[tid] == 0) {  // not yet found
                    for (int i = 0; i < chunk_size; i++) {
                        if (shm_keys[i] == okey && shm_commit[i] < shm_receipt[i]) {
                            exists_mask_out[tid] = 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    
    // Zero out counts first if this is block 0
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x < num_priorities) {
        out_counts[threadIdx.x] = 0;
    }
    __syncthreads();
    
    // Now count using exists_mask
    if (tid < num_orders) {
        if (exists_mask_out[tid]) {
            int32_t priority = o_priority_ptr[tid];
            if (priority >= 0 && priority < num_priorities) {
                atomicAdd(&out_counts[priority], 1);
            }
        }
    }
}

// Launcher function
std::vector<torch::Tensor> q4_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate_days,
    torch::Tensor o_priority_codes,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate_days,
    torch::Tensor l_receiptdate_days,
    int32_t date_lo,
    int32_t date_hi,
    int64_t num_priorities
) {
    // Ensure all tensors are CUDA and contiguous
    auto tensors = {o_orderkey, o_orderdate_days, o_priority_codes, l_orderkey, l_commitdate_days, l_receiptdate_days};
    for (auto t : tensors) {
        if (!t.is_cuda()) t = t.cuda();
    }
    o_orderkey = o_orderkey.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    o_priority_codes = o_priority_codes.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate_days = l_commitdate_days.contiguous();
    l_receiptdate_days = l_receiptdate_days.contiguous();
    
    int64_t num_orders = o_orderkey.numel();
    int64_t num_lineitems = l_orderkey.numel();
    
    // Allocate output tensors
    auto out_counts = torch::zeros({num_priorities}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto exists_mask = torch::zeros({num_orders}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    
    // Launch fused kernel
    int blocks = (num_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    blocks = max(blocks, (num_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE);
    // Cap blocks for H100 (132 SMs * maybe 2-4 times for occupancy)
    blocks = min(blocks, 528);  // ~4x SMs for hiding latency
    
    q4_fused<<<blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_priority_codes.data_ptr<int32_t>(),
        num_orders,
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate_days.data_ptr<int32_t>(),
        l_receiptdate_days.data_ptr<int32_t>(),
        num_lineitems,
        date_lo, date_hi,
        num_priorities,
        out_counts.data_ptr<int64_t>(),
        exists_mask.data_ptr<int32_t>()
    );
    
    // Find nonzero priority groups
    auto nonzero_ids = torch::zeros({num_priorities}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto nonzero_vals = torch::zeros({num_priorities}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto num_nonzero = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    
    int nz_blocks = (num_priorities + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q4_find_nonzero<<<nz_blocks, BLOCK_SIZE>>>(
        out_counts.data_ptr<int64_t>(),
        nonzero_ids.data_ptr<int64_t>(),
        nonzero_vals.data_ptr<int64_t>(),
        num_priorities,
        num_nonzero.data_ptr<int32_t>()
    );
    
    // Trim to actual number of nonzero groups
    int32_t h_num_nonzero = num_nonzero.item<int32_t>();
    auto final_ids = nonzero_ids.slice(0, 0, h_num_nonzero);
    auto final_vals = nonzero_vals.slice(0, 0, h_num_nonzero);
    
    return {final_ids, final_vals, nonzero_ids, nonzero_vals};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 query (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q4_cuda_")
    cu_path = os.path.join(tmpdir, "_q4_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q4_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _launch_q4(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_priority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Launch the fused CUDA kernel for Q4.
    Returns (priority_ids, counts) tensors on GPU.
    """
    result = _EXT.q4_launcher(
        o_orderkey, o_orderdate_days, o_priority_codes,
        l_orderkey, l_commitdate_days, l_receiptdate_days,
        date_lo_days, date_hi_days, num_priorities,
    )
    # result is a list: [final_ids, final_vals, nonzero_ids, nonzero_vals]
    # final_ids and final_vals are already trimmed
    return result[0], result[1]


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: 
        SELECT o_orderpriority, count(*) AS order_count 
        FROM orders 
        WHERE o_orderdate >= CAST('1993-07-01' AS date) 
          AND o_orderdate < CAST('1993-10-01' AS date) 
          AND EXISTS (
              SELECT * FROM lineitem 
              WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate
          )
        GROUP BY o_orderpriority 
        ORDER BY o_orderpriority;
    
    Description: 
        TPC-H Q4 - Counts orders per priority within a date range where at least one 
        lineitem shipped late (commit before receipt).
        
        This optimized implementation uses:
        - cuDF: string encoding (categorical), date conversion, data loading
        - CUDA (fused kernel): 
            Combined filter and aggregate in a single kernel pass over orders and lineitems.
            Uses shared memory to cache lineitem chunks for order key lookup.
            Reduces memory traffic by avoiding intermediate materialization.
            One kernel launch for the entire hot path instead of multiple Torch operations.
    
    Params:
        tables (dict): Dictionary of cudf DataFrames containing 'orders' and 'lineitem'.
        date_lo (str): Inclusive lower bound for o_orderdate (default "1993-07-01").
        date_hi (str): Exclusive upper bound for o_orderdate (default "1993-10-01").
    
    Returns:
        cudf.DataFrame: Two columns - o_orderpriority (object), order_count (int64).
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode o_orderpriority as categorical for groupby on GPU
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes  # int codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # Convert to torch tensors on GPU
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_days_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receiptdate_days_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    # Compute using fused CUDA kernel
    priority_ids_t, counts_t = _launch_q4(
        o_orderkey_t,
        o_orderdate_days_t,
        o_priority_codes_t,
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    # Map codes back to priority strings and sort
    priority_ids_host = priority_ids_t.cpu().tolist()
    counts_host = counts_t.cpu().tolist()
    
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_host,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
