import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/unique.h>
#include <thrust/binary_search.h>
#include <iostream>
#include <vector>
#include <algorithm>

#define BLOCK_SIZE 1024

// Kernel to filter lineitems: keep only those where commit < receipt
__global__ void filter_lineitems_kernel(
    const int64_t* __restrict__ order_keys,
    const int32_t* __restrict__ commit_dates,
    const int32_t* __restrict__ receipt_dates,
    int64_t* __restrict__ out_keys,
    int64_t* __restrict__ valid_mask,
    int64_t n_lineitems,
    int64_t* out_count
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lineitems) return;
    
    if (commit_dates[idx] < receipt_dates[idx]) {
        out_keys[idx] = order_keys[idx];
        valid_mask[idx] = 1;
    } else {
        valid_mask[idx] = 0;
    }
}

// Kernel to count qualifying orders and aggregate by priority
__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate,
    const int32_t* __restrict__ o_priority,
    const int64_t* __restrict__ qualifying_keys,
    int64_t n_orders,
    int64_t n_qualifying,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities,
    int32_t* __restrict__ counts_out
) {
    __shared__ int32_t block_counts[16];  // Assume max 16 priorities
    int32_t tid = threadIdx.x;
    
    // Initialize shared memory
    if (tid < num_priorities) {
        block_counts[tid] = 0;
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_orders) {
        // Filter by date range
        int32_t order_date = o_orderdate[idx];
        if (order_date >= date_lo && order_date < date_hi) {
            // Check if orderkey exists in qualifying keys (binary search)
            int64_t key = o_orderkey[idx];
            bool found = thrust::binary_search(
                thrust::device,
                qualifying_keys,
                qualifying_keys + n_qualifying,
                key
            );
            if (found) {
                int32_t priority = o_priority[idx];
                if (priority >= 0 && priority < num_priorities) {
                    atomicAdd(&block_counts[priority], 1);
                }
            }
        }
    }
    
    __syncthreads();
    
    // Reduce block counts to global
    if (tid < num_priorities) {
        int32_t count = block_counts[tid];
        if (count > 0) {
            atomicAdd(&counts_out[tid], count);
        }
    }
}

torch::Tensor query_launcher(
    torch::Tensor o_orderkey,
    torch::Tensor o_orderdate,
    torch::Tensor o_priority,
    torch::Tensor l_orderkey,
    torch::Tensor l_commitdate,
    torch::Tensor l_receiptdate,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities
) {
    TORCH_CHECK(o_orderkey.is_cuda(), "o_orderkey must be CUDA tensor");
    TORCH_CHECK(o_orderdate.is_cuda(), "o_orderdate must be CUDA tensor");
    TORCH_CHECK(o_priority.is_cuda(), "o_priority must be CUDA tensor");
    TORCH_CHECK(l_orderkey.is_cuda(), "l_orderkey must be CUDA tensor");
    TORCH_CHECK(l_commitdate.is_cuda(), "l_commitdate must be CUDA tensor");
    TORCH_CHECK(l_receiptdate.is_cuda(), "l_receiptdate must be CUDA tensor");
    
    // Ensure contiguous
    o_orderkey = o_orderkey.contiguous();
    o_orderdate = o_orderdate.contiguous();
    o_priority = o_priority.contiguous();
    l_orderkey = l_orderkey.contiguous();
    l_commitdate = l_commitdate.contiguous();
    l_receiptdate = l_receiptdate.contiguous();
    
    int64_t n_orders = o_orderkey.numel();
    int64_t n_lineitems = l_orderkey.numel();
    
    // Step 1: Filter lineitems where commit < receipt
    // We need to first count how many pass the filter
    auto filtered_keys_opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    torch::Tensor filtered_keys = torch::empty({n_lineitems}, filtered_keys_opts);
    torch::Tensor valid_mask = torch::zeros({n_lineitems}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    
    int64_t filter_blocks = (n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_lineitems_kernel<<<filter_blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate.data_ptr<int32_t>(),
        l_receiptdate.data_ptr<int32_t>(),
        filtered_keys.data_ptr<int64_t>(),
        valid_mask.data_ptr<int64_t>(),
        n_lineitems,
        nullptr
    );
    
    // Count valid entries
    int64_t n_valid = thrust::reduce(
        thrust::device,
        valid_mask.data_ptr<int64_t>(),
        valid_mask.data_ptr<int64_t>() + n_lineitems,
        0
    );
    
    // Compact the filtered keys
    torch::Tensor compacted_keys = torch::empty({n_valid}, filtered_keys_opts);
    // Use thrust to compact - copy only valid indices
    // For simplicity, let's just sort and unique the whole thing
    // Actually, let's use a simpler approach: sort all filtered keys then unique
    
    // Sort the filtered keys
    thrust::sort(thrust::device, filtered_keys.data_ptr<int64_t>(), filtered_keys.data_ptr<int64_t>() + n_lineitems);
    
    // Find unique (use thrust::unique)
    auto unique_end = thrust::unique(thrust::device, filtered_keys.data_ptr<int64_t>(), filtered_keys.data_ptr<int64_t>() + n_lineitems);
    int64_t n_qualifying = unique_end - filtered_keys.data_ptr<int64_t>();
    
    // Allocate output counts
    auto counts_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    torch::Tensor counts = torch::zeros({num_priorities}, counts_opts);
    
    // Main query kernel with binary search
    int64_t query_blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    count_orders_kernel<<<query_blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate.data_ptr<int32_t>(),
        o_priority.data_ptr<int32_t>(),
        filtered_keys.data_ptr<int64_t>(),
        n_orders,
        n_qualifying,
        date_lo,
        date_hi,
        num_priorities,
        counts.data_ptr<int32_t>()
    );
    
    cudaDeviceSynchronize();
    
    // Convert to int64 and return
    return counts.to(torch::kInt64);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("query_launcher", &query_launcher, "TPC-H Q4 CUDA kernel");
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


def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_orderpriority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CUDA hot path for TPC-H Q4: filter orders by date, check EXISTS via sorted unique keys,
    aggregate by priority. Uses sorted unique for exact membership testing.
    """
    counts = _EXT.query_launcher(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )
    
    # Get non-zero priorities
    nz = counts > 0
    priority_ids = torch.arange(num_priorities, device=counts.device, dtype=torch.int64)[nz]
    final_counts = counts[nz]
    
    return priority_ids, final_counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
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

    priority_ids_t, counts_t = _query_core(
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
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
