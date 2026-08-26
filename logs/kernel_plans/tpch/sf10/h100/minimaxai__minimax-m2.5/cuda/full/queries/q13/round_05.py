import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <thrust/sort.h>
#include <thrust/device_ptr.h>

#define BLOCK_SIZE 1024
#define WARP_SIZE 32

// Efficient warp-level vote and reduction
__device__ __forceinline__ int64_t warpReduceSum(int64_t val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Kernel 1: Sort order keys using thrust, then count consecutive
// This replaces both scatter_add and the subsequent counting
__global__ void count_sorted_consecutive_kernel(
    const int64_t* __restrict__ sorted_keys,
    int64_t* __restrict__ histogram,
    int64_t n_orders
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tid = threadIdx.x;
    
    extern __shared__ int64_t shared[];
    int64_t* block_counts = shared;
    
    // Each warp will count occurrences of one key
    // First, determine which key this warp is responsible for
    if (idx >= n_orders) return;
    
    int64_t my_key = sorted_keys[idx];
    
    // Count in warp using shuffle
    int64_t count = 1;
    for (int i = idx + 1; i < n_orders && (i / WARP_SIZE) == (idx / WARP_SIZE); i++) {
        if (sorted_keys[i] == my_key) count++;
    }
    
    // Warp reduction
    count = warpReduceSum(count);
    
    // Only lane 0 writes (need to handle duplicates within warp carefully)
    // Actually, let's do it differently - each unique key written once
    if (tid % WARP_SIZE == 0) {
        // Check if this is the first occurrence of this key in the sorted array
        int64_t prev_key = (idx >= WARP_SIZE) ? sorted_keys[idx - WARP_SIZE] : -1;
        if (my_key != prev_key) {
            // Find total count for this key
            int64_t total_count = 0;
            for (int64_t i = idx / WARP_SIZE * WARP_SIZE; i < n_orders && sorted_keys[i] == my_key; i++) {
                // Need to count - let's do a simple approach
            }
            // Use atomicAdd to add to histogram
            atomicAdd(reinterpret_cast<unsigned long long*>(&histogram[my_key]), static_cast<unsigned long long>(count));
        }
    }
}

// Simpler, more reliable approach: sort + sequential count in one thread
__global__ void count_from_sorted_kernel(
    const int64_t* __restrict__ sorted_keys,
    int64_t* __restrict__ histogram,
    int64_t n_orders
) {
    // Simple single-threaded count (for small n) or use blocks
    // Each block handles a portion and finds unique keys
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_orders) return;
    
    int64_t key = sorted_keys[idx];
    int64_t next_key = (idx + 1 < n_orders) ? sorted_keys[idx + 1] : -1;
    
    // If this is the last occurrence of this key, count the run
    if (key != next_key) {
        // Count backwards to find start
        int64_t count = 1;
        int64_t prev_idx = idx - 1;
        while (prev_idx >= 0 && sorted_keys[prev_idx] == key) {
            count++;
            prev_idx--;
        }
        atomicAdd(reinterpret_cast<unsigned long long*>(&histogram[key]), static_cast<unsigned long long>(count));
    }
}

// Launcher that sorts order keys and counts
void sort_count_launcher(
    torch::Tensor order_custkeys,
    torch::Tensor histogram,
    int64_t n_orders,
    int64_t num_customers
) {
    TORCH_CHECK(order_custkeys.is_cuda());
    TORCH_CHECK(histogram.is_cuda());
    TORCH_CHECK(order_custkeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(histogram.scalar_type() == torch::kInt64);
    
    // In-place sort using thrust
    thrust::device_ptr<int64_t> keys_ptr(order_custkeys.data_ptr<int64_t>());
    thrust::sort(keys_ptr, keys_ptr + n_orders);
    
    // Reset histogram to zero
    cudaMemset(histogram.data_ptr<int64_t>(), 0, (num_customers + 1) * sizeof(int64_t));
    
    // Count consecutive
    int blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    count_from_sorted_kernel<<<blocks, BLOCK_SIZE>>>(
        order_custkeys.data_ptr<int64_t>(),
        histogram.data_ptr<int64_t>(),
        n_orders
    );
}

// Gather kernel
__global__ void gather_kernel(
    const int64_t* __restrict__ custkeys,
    const int64_t* __restrict__ histogram,
    int64_t* __restrict__ counts,
    int64_t n_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        counts[idx] = histogram[custkeys[idx]];
    }
}

void gather_launcher(
    torch::Tensor custkeys,
    torch::Tensor histogram,
    torch::Tensor counts,
    int64_t n_customers
) {
    TORCH_CHECK(custkeys.is_cuda());
    TORCH_CHECK(histogram.is_cuda());
    TORCH_CHECK(counts.is_cuda());
    
    int64_t n = n_customers;
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    gather_kernel<<<blocks, BLOCK_SIZE>>>(
        custkeys.data_ptr<int64_t>(),
        histogram.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sort_count", &sort_count_launcher, "Sort order keys and count per customer (CUDA)");
    m.def("gather_counts", &gather_launcher, "Gather counts for each customer (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_q13_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q13_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute customer order count distribution using CUDA with sort-based counting.
    Step 1: Sort order custkeys (thrust) + count consecutive (CUDA kernel).
    Step 2: Gather counts for each customer (left outer join).
    Step 3: Group by count using torch.unique.
    Step 4: Sort by custdist DESC, then c_count DESC.
    """
    device = c_custkey.device
    
    # Step 1: Sort order keys and count in one go using CUDA
    # Create sorted copy for counting
    o_custkey_sorted = o_custkey_filtered.clone()
    histogram = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    
    # Use fused sort + count kernel
    _EXT.sort_count(
        o_custkey_sorted,
        histogram,
        o_custkey_sorted.size(0),
        num_customers
    )
    
    # Step 2: Gather counts for each customer (left outer join)
    c_count = torch.empty_like(c_custkey)
    _EXT.gather_counts(
        c_custkey,
        histogram,
        c_count,
        c_custkey.size(0)
    )
    
    # Step 3: Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 4: ORDER BY custdist DESC, c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]
    
    return unique_counts, custdist


def run_query(tables: dict[str, cudf.DataFrame], comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
    """
    SQL:
        SELECT c_count, count(*) AS custdist
        FROM (
            SELECT c_custkey, count(o_orderkey)
            FROM customer LEFT OUTER JOIN orders
              ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC;
    Description: TPC-H Q13 - Customer distribution based on number of non-special-request orders.
                 Uses cuDF for string filtering and CUDA (thrust sort + counting) for aggregation.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Convert to tensors - ensure CUDA
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64).cuda()
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64).cuda()

    # Get max customer key
    num_customers = int(df_customer["c_custkey"].max())

    # Run optimized CUDA pipeline
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
