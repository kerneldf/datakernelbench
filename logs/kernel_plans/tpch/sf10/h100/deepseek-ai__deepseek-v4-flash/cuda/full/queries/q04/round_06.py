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

// Kernel to find qualifying lineitems and collect their order keys using per-warp bucket sort
__global__ void find_qualifying_keys(
    const int64_t* __restrict__ l_orderkey_ptr,
    const int32_t* __restrict__ l_commitdate_ptr,
    const int32_t* __restrict__ l_receiptdate_ptr,
    int64_t num_lineitems,
    int64_t* __restrict__ qual_keys_out
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // Each thread checks if its lineitem qualifies and just writes the key
    // We'll let the host collect based on a marker (negative sentinel)
    if (tid < num_lineitems) {
        if (l_commitdate_ptr[tid] < l_receiptdate_ptr[tid]) {
            qual_keys_out[tid] = l_orderkey_ptr[tid];
        } else {
            qual_keys_out[tid] = -1;  // sentinel for non-qualifying
        }
    }
}

// Kernel to filter orders and count by priority, using shared memory binary search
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
    
    // Cache qual_keys in shared memory if small enough
    __shared__ int64_t shm_keys[BLOCK_SIZE];
    if (threadIdx.x < num_qual_keys && threadIdx.x < BLOCK_SIZE) {
        shm_keys[threadIdx.x] = qual_keys[threadIdx.x];
    }
    __syncthreads();
    
    if (tid < num_orders) {
        int64_t okey = o_orderkey_ptr[tid];
        int32_t odate = o_orderdate_ptr[tid];
        
        if (odate >= date_lo && odate < date_hi) {
            int32_t priority = o_priority_ptr[tid];
            
            bool found = false;
            int lo = 0;
            int hi = num_qual_keys - 1;
            while (lo <= hi) {
                int mid = lo + (hi - lo) / 2;
                int64_t mid_key = (mid < BLOCK_SIZE) ? shm_keys[mid] : qual_keys[mid];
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
    o_orderkey = o_orderkey.contiguous().cuda();
    o_orderdate_days = o_orderdate_days.contiguous().cuda();
    o_priority_codes = o_priority_codes.contiguous().cuda();
    l_orderkey = l_orderkey.contiguous().cuda();
    l_commitdate_days = l_commitdate_days.contiguous().cuda();
    l_receiptdate_days = l_receiptdate_days.contiguous().cuda();
    
    int64_t num_orders = o_orderkey.numel();
    int64_t num_lineitems = l_orderkey.numel();
    
    // Allocate input-aligned array for qualifying markers
    auto qual_markers = torch::zeros({num_lineitems}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    int li_blocks = (num_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (li_blocks > 528) li_blocks = 528;
    
    find_qualifying_keys<<<li_blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate_days.data_ptr<int32_t>(),
        l_receiptdate_days.data_ptr<int32_t>(),
        num_lineitems,
        qual_markers.data_ptr<int64_t>()
    );
    
    // Extract qualifying keys on CPU
    auto markers_cpu = qual_markers.cpu();
    auto mask = markers_cpu >= 0;
    auto qual_keys_tensor = markers_cpu.masked_select(mask);
    int64_t h_count = qual_keys_tensor.numel();
    
    // Allocate output counts
    auto out_counts = torch::zeros({num_priorities}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    if (h_count > 0) {
        // Sort qualifying keys
        auto qual_keys_sorted = std::get<0>(qual_keys_tensor.sort());
        auto qual_keys_sorted_gpu = qual_keys_sorted.cuda();
        
        int ord_blocks = (num_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (ord_blocks > 528) ord_blocks = 528;
        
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
    }
    
    return {out_counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4_launcher", &q4_launcher, "TPC-H Q4 (CUDA)");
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
) -> torch.Tensor:
    result = _EXT.q4_launcher(
        o_orderkey, o_orderdate_days, o_priority_codes,
        l_orderkey, l_commitdate_days, l_receiptdate_days,
        date_lo_days, date_hi_days, num_priorities,
    )
    return result[0]

def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders
         WHERE o_orderdate >= CAST('1993-07-01' AS date)
           AND o_orderdate < CAST('1993-10-01' AS date)
           AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate)
         GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one
                 lineitem shipped late (commit before receipt). Uses CUDA kernels for 
                 filter-exists-count fusion in two GPU passes plus CPU sort.
    Params:
        tables: dict of cudf DataFrames containing 'orders' and 'lineitem'.
        date_lo: inclusive lower bound for o_orderdate.
        date_hi: exclusive upper bound for o_orderdate.
    Returns:
        cudf.DataFrame with columns o_orderpriority (object) and order_count (int64).
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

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

    counts_t = _launch_q4(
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

    counts_cpu = counts_t.cpu()
    nonzero_mask = counts_cpu > 0
    nonzero_indices = torch.nonzero(nonzero_mask).flatten()
    nonzero_vals = counts_cpu.index_select(0, nonzero_indices)

    priority_ids_host = nonzero_indices.tolist()
    counts_host = nonzero_vals.tolist()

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
