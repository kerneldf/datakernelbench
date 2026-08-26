import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024
#define MAX_PRIORITIES 64

// Kernel to mark qualifying lineitems (commitdate < receiptdate) and build unique order key list
__global__ void find_qualifying_keys(
    const int64_t* __restrict__ l_orderkey_ptr,
    const int32_t* __restrict__ l_commitdate_ptr,
    const int32_t* __restrict__ l_receiptdate_ptr,
    int64_t num_lineitems,
    int64_t* __restrict__ qual_keys_out,
    int64_t* __restrict__ qual_key_flags,  // bitmap for O(n) lookup (1 if key exists)
    int64_t max_key
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_lineitems) {
        if (l_commitdate_ptr[tid] < l_receiptdate_ptr[tid]) {
            int64_t okey = l_orderkey_ptr[tid];
            // Use atomic to store key (sorted later on host)
            int64_t idx = atomicAdd(&qual_keys_out[0], 1);
            if (idx < 100000000) {  // safety bound
                qual_keys_out[idx + 1] = okey;
            }
            // Also set flag for fast lookup (if key range is manageable)
            // We'll use this for approximate lookups or not at all
        }
    }
}

// Kernel to filter orders and count by priority
__global__ void filter_and_count(
    const int64_t* __restrict__ o_orderkey_ptr,
    const int32_t* __restrict__ o_orderdate_ptr,
    const int32_t* __restrict__ o_priority_ptr,
    int64_t num_orders,
    int32_t date_lo,
    int32_t date_hi,
    const int64_t* __restrict__ qual_keys,
    int64_t num_qual_keys,
    int64_t* __restrict__ out_counts,
    int64_t num_priorities
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_orders) {
        int64_t okey = o_orderkey_ptr[tid];
        int32_t odate = o_orderdate_ptr[tid];
        
        // Check date range
        if (odate >= date_lo && odate < date_hi) {
            int32_t priority = o_priority_ptr[tid];
            
            // Binary search for okey in sorted qual_keys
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
            
            if (found && priority >= 0 && priority < num_priorities) {
                atomicAdd((unsigned long long*)&out_counts[priority], 1ULL);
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
    o_orderkey = o_orderkey.contiguous().cuda();
    o_orderdate_days = o_orderdate_days.contiguous().cuda();
    o_priority_codes = o_priority_codes.contiguous().cuda();
    l_orderkey = l_orderkey.contiguous().cuda();
    l_commitdate_days = l_commitdate_days.contiguous().cuda();
    l_receiptdate_days = l_receiptdate_days.contiguous().cuda();
    
    int64_t num_orders = o_orderkey.numel();
    int64_t num_lineitems = l_orderkey.numel();
    
    // Allocate output for qualifying keys (max possible is num_lineitems)
    auto qual_keys = torch::zeros({num_lineitems + 1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    // qual_keys[0] stores count, rest store keys
    
    // First pass: find qualifying lineitems
    int li_blocks = (num_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    li_blocks = min(li_blocks, 528);  // cap for H100
    
    find_qualifying_keys<<<li_blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate_days.data_ptr<int32_t>(),
        l_receiptdate_days.data_ptr<int32_t>(),
        num_lineitems,
        qual_keys.data_ptr<int64_t>(),  // qual_keys[0] = count
        nullptr,
        0
    );
    
    // Get the count of qualifying keys and sort on host
    int64_t h_count = qual_keys[0].item<int64_t>();
    
    // Allocate sorted keys on CPU, sort them
    auto qual_keys_cpu = qual_keys.slice(0, 1, h_count + 1).cpu();
    auto qual_keys_sorted = std::get<0>(qual_keys_cpu.sort());
    
    // Copy sorted keys back to GPU
    auto qual_keys_sorted_gpu = qual_keys_sorted.cuda();
    
    // Allocate output counts
    auto out_counts = torch::zeros({num_priorities}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    // Second pass: filter orders and count
    int ord_blocks = (num_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    ord_blocks = min(ord_blocks, 528);
    
    filter_and_count<<<ord_blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        o_priority_codes.data_ptr<int32_t>(),
        num_orders,
        date_lo, date_hi,
        qual_keys_sorted_gpu.data_ptr<int64_t>(),
        h_count,
        out_counts.data_ptr<int64_t>(),
        num_priorities
    );
    
    // Find nonzero priority groups
    auto nonzero_ids = torch::zeros({num_priorities}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto nonzero_vals = torch::zeros({num_priorities}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto num_nonzero = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    
    // Copy counts to CPU for simplicity
    auto counts_cpu = out_counts.cpu();
    auto ids_list = torch::nonzero(counts_cpu > 0).squeeze();
    auto vals_list = counts_cpu.index_select(0, ids_list);
    
    return {ids_list.cuda(), vals_list.cuda()};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 (CUDA): filter orders by date, exist check on lineitem, count by priority");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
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
    Launch the CUDA kernel for Q4 hot path.
    Returns (priority_ids, counts) tensors on GPU.
    """
    result = _EXT.q4_launcher(
        o_orderkey, o_orderdate_days, o_priority_codes,
        l_orderkey, l_commitdate_days, l_receiptdate_days,
        date_lo_days, date_hi_days, num_priorities,
    )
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
        
        Optimized path using CUDA kernels:
        - Pass 1 (CUDA kernel): Identify qualifying lineitems (l_commitdate < l_receiptdate),
          collect their order keys into a list, then sort on host.
        - Pass 2 (CUDA kernel): Filter orders by date range, binary search in sorted
          qualifying keys, and atomicAdd to priority count bins.
        - Reduces memory traffic by avoiding intermediate materialization of filtered arrays
          and using a two-pass approach that minimizes global memory roundtrips.
    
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
    priority_codes = priority_cat.cat.codes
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

    # Compute using CUDA kernels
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
    
    # Handle case where no priorities match
    if len(priority_ids_host) == 0:
        result = cudf.DataFrame({
            "o_orderpriority": cudf.Series([], dtype="object"),
            "order_count": cudf.Series([], dtype="int64"),
        })
        return result
    
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_host,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
