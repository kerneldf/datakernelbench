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

#define BLOCK_SIZE 256
#define WARP_SIZE 32

// Kernel to scan lineitems and mark qualifying order keys using a bitmap per warp
__global__ void mark_qualifying_lineitems(
    const int64_t* __restrict__ l_orderkey_ptr,
    const int32_t* __restrict__ l_commitdate_ptr,
    const int32_t* __restrict__ l_receiptdate_ptr,
    int64_t num_lineitems,
    int64_t* __restrict__ qual_out,
    int32_t* __restrict__ qual_count
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_lineitems) {
        if (l_commitdate_ptr[tid] < l_receiptdate_ptr[tid]) {
            int64_t okey = l_orderkey_ptr[tid];
            int64_t pos = atomicAdd((unsigned long long*)qual_count, 1ULL);
            if (pos < 200000000LL) {
                qual_out[pos] = okey;
            }
        }
    }
}

// Kernel to filter orders by date and check EXISTS via binary search, count by priority
__global__ void filter_count_orders(
    const int64_t* __restrict__ o_orderkey_ptr,
    const int32_t* __restrict__ o_orderdate_ptr,
    const int32_t* __restrict__ o_priority_ptr,
    int64_t num_orders,
    int32_t date_lo,
    int32_t date_hi,
    const int64_t* __restrict__ qual_keys_sorted,
    int64_t num_qual_keys,
    int64_t* __restrict__ out_counts,
    int64_t num_priorities
) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_orders) {
        int64_t okey = o_orderkey_ptr[tid];
        int32_t odate = o_orderdate_ptr[tid];
        
        if (odate >= date_lo && odate < date_hi) {
            int32_t priority = o_priority_ptr[tid];
            
            // Binary search
            bool found = false;
            int64_t lo = 0;
            int64_t hi = num_qual_keys - 1;
            while (lo <= hi) {
                int64_t mid = lo + (hi - lo) / 2;
                int64_t mid_key = qual_keys_sorted[mid];
                if (mid_key == okey) {
                    found = true;
                    break;
                } else if (mid_key < okey) {
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            
            if (found && priority >= 0 && priority < (int64_t)num_priorities) {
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
    
    // Allocate output buffers
    auto qual_keys = torch::zeros({num_lineitems + 1}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto qual_count = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    
    // Launch mark kernel
    int li_blocks = (num_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (li_blocks > 528) li_blocks = 528;
    
    mark_qualifying_lineitems<<<li_blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate_days.data_ptr<int32_t>(),
        l_receiptdate_days.data_ptr<int32_t>(),
        num_lineitems,
        qual_keys.data_ptr<int64_t>(),
        qual_count.data_ptr<int32_t>()
    );
    
    // Allocate counts output
    auto out_counts = torch::zeros({num_priorities}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    
    // Get count from GPU
    int32_t h_count = qual_count.item<int32_t>();
    
    if (h_count > 0) {
        // Extract actual keys and sort on CPU
        auto qual_keys_cpu = qual_keys.slice(0, 0, h_count).cpu();
        auto qual_keys_sorted = std::get<0>(qual_keys_cpu.sort());
        auto qual_keys_sorted_gpu = qual_keys_sorted.cuda();
        
        int ord_blocks = (num_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (ord_blocks > 528) ord_blocks = 528;
        
        filter_count_orders<<<ord_blocks, BLOCK_SIZE>>>(
            o_orderkey.data_ptr<int64_t>(),
            o_orderdate_days.data_ptr<int32_t>(),
            o_priority_codes.data_ptr<int32_t>(),
            num_orders,
            date_lo, date_hi,
            qual_keys_sorted_gpu.data_ptr<int64_t>(),
            (int64_t)h_count,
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
    SQL: SELECT o_orderpriority, count(*) AS order_count
         FROM orders
         WHERE o_orderdate >= CAST('1993-07-01' AS date)
           AND o_orderdate < CAST('1993-10-01' AS date)
           AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate)
         GROUP BY o_orderpriority ORDER BY o_orderpriority;

    Description: TPC-H Q4 - counts orders per priority within a date range where
                 at least one lineitem was "late" (commit before receipt).

                 Optimized CUDA path:
                 1) GPU kernel marks all qualifying lineitems (l_commitdate < l_receiptdate)
                    and collects their order keys into a list.
                 2) Keys are sorted on CPU.
                 3) GPU kernel filters orders by date range, binary searches the sorted keys
                    to check EXISTS, and atomically increments the priority count bin.

                 This fuses the filter + EXISTS check + GROUP BY count into a single pass
                 over orders, avoiding intermediate materialization of filtered arrays.

    Params:
        tables: dict of cudf DataFrames containing 'orders' and 'lineitem'.
        date_lo: inclusive lower bound for o_orderdate (default "1993-07-01").
        date_hi: exclusive upper bound for o_orderdate (default "1993-10-01").

    Returns:
        cudf.DataFrame with columns o_orderpriority (object) and order_count (int64).
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode priority as categorical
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

    # Compute using CUDA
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

    # Extract nonzero priorities on CPU
    counts_cpu = counts_t.cpu()
    nonzero_mask = counts_cpu > 0
    nonzero_indices = torch.nonzero(nonzero_mask).flatten()
    nonzero_vals = counts_cpu.index_select(0, nonzero_indices)

    priority_ids_host = nonzero_indices.tolist()
    counts_host = nonzero_vals.tolist()

    # Build result DataFrame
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
