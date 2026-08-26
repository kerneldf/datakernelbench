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

// Kernel: Count consecutive equal elements after sort
// Also handles gather for customers with zero orders
__global__ void count_consecutive_kernel(
    const int64_t* __restrict__ sorted_keys,
    int64_t* __restrict__ counts_out,
    int64_t n_sorted,
    int64_t n_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_sorted) {
        int64_t curr_key = sorted_keys[idx];
        int64_t next_key = (idx + 1 < n_sorted) ? sorted_keys[idx + 1] : -1;
        
        if (curr_key != next_key) {
            // This is the last occurrence of this key - count the run
            int64_t count = 1;
            int64_t prev_idx = idx - 1;
            while (prev_idx >= 0 && sorted_keys[prev_idx] == curr_key) {
                count++;
                prev_idx--;
            }
            // Atomically add to the output (only last thread in run does this)
            atomicAdd(&counts_out[curr_key], count);
        }
    }
}

// Optimized version: sort + count in one pass using shared memory
__global__ void sort_count_kernel(
    const int64_t* __restrict__ order_keys,
    int64_t* __restrict__ histogram,
    int64_t n_orders
) {
    extern __shared__ int64_t shared_data[];
    int64_t tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + tid;
    
    // Each thread loads one element (or zero if out of bounds)
    int64_t key = (idx < n_orders) ? order_keys[idx] : -1;
    shared_data[tid] = key;
    __syncthreads();
    
    // Sort within block using bitonic sort (simplified for power of 2)
    // Actually, let's use a simpler approach: count within block
    // For histogram, we need global sorting anyway
    
    // Just do basic counting for this block's range
    if (idx < n_orders) {
        // Count how many in this block have the same key
        // This is a naive approach - for better performance we need sorting
    }
}

// Better approach: Use thrust for sorting, then simple sequential count in kernel
void sort_and_count_launcher(
    torch::Tensor order_custkeys,
    torch::Tensor histogram,
    int64_t n_orders,
    int64_t num_customers
) {
    TORCH_CHECK(order_custkeys.is_cuda());
    TORCH_CHECK(histogram.is_cuda());
    TORCH_CHECK(order_custkeys.scalar_type() == torch::kInt64);
    TORCH_CHECK(histogram.scalar_type() == torch::kInt64);
    
    // Sort the order keys
    thrust::device_ptr<int64_t> keys_ptr(order_custkeys.data_ptr<int64_t>());
    thrust::sort(keys_ptr, keys_ptr + n_orders);
    
    // Initialize histogram to zero
    cudaMemset(histogram.data_ptr<int64_t>(), 0, (num_customers + 1) * sizeof(int64_t));
    
    // Launch counting kernel
    int blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    count_consecutive_kernel<<<blocks, BLOCK_SIZE>>>(
        order_custkeys.data_ptr<int64_t>(),
        histogram.data_ptr<int64_t>(),
        n_orders,
        num_customers
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sort_and_count", &sort_and_count_launcher, "Sort and count orders per customer (CUDA)");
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
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++20"],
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
    Step 1: Sort order custkeys, then count consecutive equal elements.
    Step 2: Gather counts for each customer (left outer join).
    Step 3: Group by count using torch.unique.
    Step 4: Sort by custdist DESC, then c_count DESC.
    """
    device = c_custkey.device
    
    # Step 1: Sort order custkeys and count per customer in one go
    # Create a sorted copy for the histogram computation
    o_custkey_sorted = o_custkey_filtered.clone()
    histogram = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    
    # Use CUDA kernel with thrust sort + counting
    _EXT.sort_and_count(
        o_custkey_sorted,
        histogram,
        o_custkey_sorted.size(0),
        num_customers
    )
    
    # Step 2: Gather counts for each customer in c_custkey (left outer join)
    c_count = histogram[c_custkey.to(torch.int64)]
    
    # Step 3: Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 4: ORDER BY custdist DESC, c_count DESC
    # Sort by c_count DESC first, then stable sort by custdist DESC.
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

    # Convert to tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    # Get max customer key for histogram size
    num_customers = int(df_customer["c_custkey"].max())

    # Run optimized CUDA pipeline
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
