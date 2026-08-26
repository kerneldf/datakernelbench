import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <iostream>
#include <unordered_set>
#include <vector>
#include <algorithm>

#define BLOCK_SIZE 1024
#define HASH_TABLE_SIZE 8192000  // ~8M entries for unique order keys
#define MAX_PRIORITIES 10

// Simple hash function for 64-bit integers
__device__ __forceinline__ uint64_t hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

// Bloom filter for fast membership testing
__global__ void build_bloom_filter(
    const int64_t* __restrict__ order_keys,
    const int32_t* __restrict__ commit_dates,
    const int32_t* __restrict__ receipt_dates,
    uint32_t* __restrict__ bloom_filter,
    int64_t n_lineitems
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lineitems) return;
    
    // Filter: commit < receipt (late shipment)
    if (commit_dates[idx] >= receipt_dates[idx]) return;
    
    uint64_t key = static_cast<uint64_t>(order_keys[idx]);
    
    // Use multiple hash functions for bloom filter
    uint64_t h1 = hash64(key);
    uint64_t h2 = hash64(key ^ 0x9e3779b97f4a7c15ULL);
    uint64_t h3 = hash64(key ^ 0x123456789abcdef0ULL);
    
    uint32_t idx1 = (h1 % HASH_TABLE_SIZE);
    uint32_t idx2 = (h2 % HASH_TABLE_SIZE);
    uint32_t idx3 = (h3 % HASH_TABLE_SIZE);
    
    atomicOr(&bloom_filter[idx1], 1u);
    atomicOr(&bloom_filter[idx2], 1u);
    atomicOr(&bloom_filter[idx3], 1u);
}

// Check bloom filter membership
__device__ __forceinline__ bool bloom_check(uint64_t key, const uint32_t* __restrict__ bloom_filter) {
    uint64_t h1 = hash64(key);
    uint64_t h2 = hash64(key ^ 0x9e3779b97f4a7c15ULL);
    uint64_t h3 = hash64(key ^ 0x123456789abcdef0ULL);
    
    uint32_t idx1 = (h1 % HASH_TABLE_SIZE);
    uint32_t idx2 = (h2 % HASH_TABLE_SIZE);
    uint32_t idx3 = (h3 % HASH_TABLE_SIZE);
    
    return (bloom_filter[idx1] & bloom_filter[idx2] & bloom_filter[idx3]);
}

// Main kernel with block-level reduction instead of global atomics
__global__ void query_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int32_t* __restrict__ o_orderdate,
    const int32_t* __restrict__ o_priority,
    const uint32_t* __restrict__ bloom_filter,
    int64_t n_orders,
    int32_t date_lo,
    int32_t date_hi,
    int32_t num_priorities,
    int32_t* __restrict__ counts_out
) {
    __shared__ int32_t block_counts[MAX_PRIORITIES];
    
    // Initialize shared memory
    if (threadIdx.x < MAX_PRIORITIES && threadIdx.x < num_priorities) {
        block_counts[threadIdx.x] = 0;
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread processes its element
    if (idx < n_orders) {
        // Filter by date range
        int32_t order_date = o_orderdate[idx];
        if (order_date >= date_lo && order_date < date_hi) {
            // Check bloom filter for EXISTS
            uint64_t key = static_cast<uint64_t>(o_orderkey[idx]);
            if (bloom_check(key, bloom_filter)) {
                int32_t priority = o_priority[idx];
                if (priority >= 0 && priority < num_priorities) {
                    // Use atomic add on int32
                    atomicAdd(&block_counts[priority], 1);
                }
            }
        }
    }
    
    __syncthreads();
    
    // Reduce block counts to global using thread 0
    if (threadIdx.x < MAX_PRIORITIES && threadIdx.x < num_priorities) {
        int32_t count = block_counts[threadIdx.x];
        if (count > 0) {
            atomicAdd(&counts_out[threadIdx.x], count);
        }
    }
}

struct QueryResult {
    torch::Tensor counts;
};

QueryResult query_launcher(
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
    
    // Allocate bloom filter on GPU
    auto bloom_opts = torch::TensorOptions().dtype(torch::kUInt32).device(torch::kCUDA);
    torch::Tensor bloom_filter = torch::zeros({HASH_TABLE_SIZE}, bloom_opts);
    
    // Build bloom filter from qualifying lineitems
    int64_t bloom_blocks = (n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    build_bloom_filter<<<bloom_blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_commitdate.data_ptr<int32_t>(),
        l_receiptdate.data_ptr<int32_t>(),
        bloom_filter.data_ptr<uint32_t>(),
        n_lineitems
    );
    
    // Allocate output counts - use int32 for atomicAdd compatibility
    auto counts_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    torch::Tensor counts = torch::zeros({num_priorities}, counts_opts);
    
    // Main query kernel
    int64_t query_blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    query_kernel<<<query_blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_orderdate.data_ptr<int32_t>(),
        o_priority.data_ptr<int32_t>(),
        bloom_filter.data_ptr<uint32_t>(),
        n_orders,
        date_lo,
        date_hi,
        num_priorities,
        counts.data_ptr<int32_t>()
    );
    
    cudaDeviceSynchronize();
    
    // Convert to int64
    torch::Tensor counts_int = counts.to(torch::kInt64);
    
    return {counts_int};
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
    CUDA hot path for TPC-H Q4: filter orders by date, check EXISTS via bloom filter,
    aggregate by priority. Uses fused kernel with bloom filter for semi-join.
    """
    result = _EXT.query_launcher(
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
    
    counts = result.counts
    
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
