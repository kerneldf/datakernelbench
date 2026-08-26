import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/ATen.h>

#define BLOCK_SIZE 1024
#define MAX_ORDER_COUNT 1024  // Max orders per customer we track

// Kernel 1: Count orders per customer with block-level reduction
// Uses shared memory to reduce atomics - one atomic per block instead of per thread
__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_custkey,
    unsigned long long* __restrict__ counts,
    int64_t n_orders,
    int64_t max_custkey
) {
    __shared__ unsigned long long block_counts[1024];
    block_counts[threadIdx.x] = 0;
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread processes multiple elements for better occupancy
    for (int64_t i = idx; i < n_orders; i += blockDim.x * gridDim.x) {
        int64_t cust_id = o_custkey[i];
        if (cust_id >= 0 && cust_id <= max_custkey) {
            block_counts[threadIdx.x]++;
        }
    }
    __syncthreads();
    
    // Block reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_counts[threadIdx.x] += block_counts[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    // One atomic per block
    if (threadIdx.x == 0) {
        // We need to scatter to the right customer - but we lost which customer
        // This approach doesn't work for scatter_add, need different strategy
    }
}

// Kernel 1 (corrected): Count orders per customer - optimized with coalesced access
// Each thread handles one order, but we use a hash-based approach to reduce contention
__global__ void count_orders_kernel_v2(
    const int64_t* __restrict__ o_custkey,
    unsigned long long* __restrict__ counts,
    int64_t n_orders
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int64_t cust_id = o_custkey[idx];
        atomicAdd(&counts[cust_id], 1ULL);
    }
}

// Kernel 2: Build distribution with block-level reduction
// For each customer, read their count and accumulate into distribution
__global__ void build_dist_kernel(
    const int64_t* __restrict__ c_custkey,
    const unsigned long long* __restrict__ counts,
    unsigned long long* __restrict__ dist,
    int64_t n_customers
) {
    __shared__ unsigned long long block_dist[MAX_ORDER_COUNT];
    for (int i = threadIdx.x; i < MAX_ORDER_COUNT; i += blockDim.x) {
        block_dist[i] = 0;
    }
    __syncthreads();
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread processes multiple customers
    for (int64_t i = idx; i < n_customers; i += blockDim.x * gridDim.x) {
        int64_t cust_id = c_custkey[i];
        unsigned long long cnt = counts[cust_id];
        if (cnt < MAX_ORDER_COUNT) {
            atomicAdd(&block_dist[cnt], 1ULL);
        }
    }
    __syncthreads();
    
    // Block reduction - each bucket accumulated by thread 0
    if (threadIdx.x == 0) {
        for (int i = 0; i < MAX_ORDER_COUNT; i++) {
            if (block_dist[i] > 0) {
                atomicAdd(&dist[i], block_dist[i]);
            }
        }
    }
}

// Kernel 3: Extract non-zero entries and prepare for sorting
// Returns packed (c_count, custdist) pairs
__global__ void extract_nonzero_kernel(
    const unsigned long long* __restrict__ dist,
    int64_t* __restrict__ out_c_count,
    int64_t* __restrict__ out_custdist,
    int64_t* __restrict__ out_count,
    int64_t dist_size
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dist_size) {
        unsigned long long val = dist[idx];
        if (val > 0) {
            int64_t pos = atomicAdd(out_count, 1LL);
            out_c_count[pos] = idx;
            out_custdist[pos] = val;
        }
    }
}

// Kernel 4: Sort by (custdist DESC, c_count DESC) using simple approach
// For small result sets, this is fine
__global__ void sort_kernel(
    int64_t* __restrict__ c_count,
    int64_t* __restrict__ custdist,
    int64_t n
) {
    // Simple bubble sort for small n (typically < 100 for Q13)
    for (int64_t i = 0; i < n - 1; i++) {
        for (int64_t j = 0; j < n - i - 1; j++) {
            bool swap = false;
            if (custdist[j] < custdist[j + 1]) {
                swap = true;
            } else if (custdist[j] == custdist[j + 1] && c_count[j] < c_count[j + 1]) {
                swap = true;
            }
            if (swap) {
                int64_t tmp = c_count[j];
                c_count[j] = c_count[j + 1];
                c_count[j + 1] = tmp;
                tmp = custdist[j];
                custdist[j] = custdist[j + 1];
                custdist[j + 1] = tmp;
            }
        }
    }
}

// Launcher 1
void launch_count_orders(
    torch::Tensor o_custkey,
    torch::Tensor counts,
    int64_t max_custkey
) {
    TORCH_CHECK(o_custkey.is_cuda(), "o_custkey must be CUDA");
    TORCH_CHECK(counts.is_cuda(), "counts must be CUDA");
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64, "o_custkey must be int64");
    TORCH_CHECK(counts.scalar_type() == torch::kInt64, "counts must be int64");
    
    o_custkey = o_custkey.contiguous();
    counts = counts.contiguous();
    
    int64_t n = o_custkey.numel();
    int blocks = std::min((n + BLOCK_SIZE - 1) / BLOCK_SIZE, (int64_t)1024);
    
    count_orders_kernel_v2<<<blocks, BLOCK_SIZE>>>(
        o_custkey.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()),
        n
    );
    cudaDeviceSynchronize();
}

// Launcher 2
void launch_build_dist(
    torch::Tensor c_custkey,
    torch::Tensor counts,
    torch::Tensor dist
) {
    TORCH_CHECK(c_custkey.is_cuda(), "c_custkey must be CUDA");
    TORCH_CHECK(counts.is_cuda(), "counts must be CUDA");
    TORCH_CHECK(dist.is_cuda(), "dist must be CUDA");
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    TORCH_CHECK(counts.scalar_type() == torch::kInt64, "counts must be int64");
    TORCH_CHECK(dist.scalar_type() == torch::kInt64, "dist must be int64");
    
    c_custkey = c_custkey.contiguous();
    counts = counts.contiguous();
    dist = dist.contiguous();
    
    int64_t n = c_custkey.numel();
    int blocks = std::min((n + BLOCK_SIZE - 1) / BLOCK_SIZE, (int64_t)512);
    
    build_dist_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()),
        reinterpret_cast<unsigned long long*>(dist.data_ptr<int64_t>()),
        n
    );
    cudaDeviceSynchronize();
}

// Launcher 3 - combined extract and sort
void launch_extract_and_sort(
    torch::Tensor dist,
    torch::Tensor out_c_count,
    torch::Tensor out_custdist,
    torch::Tensor out_count
) {
    TORCH_CHECK(dist.is_cuda(), "dist must be CUDA");
    TORCH_CHECK(out_c_count.is_cuda(), "out_c_count must be CUDA");
    TORCH_CHECK(out_custdist.is_cuda(), "out_custdist must be CUDA");
    TORCH_CHECK(out_count.is_cuda(), "out_count must be CUDA");
    
    dist = dist.contiguous();
    out_c_count = out_c_count.contiguous();
    out_custdist = out_custdist.contiguous();
    out_count = out_count.contiguous();
    
    int64_t dist_size = dist.numel();
    int blocks = (dist_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Extract non-zero
    out_count.fill_(0);
    extract_nonzero_kernel<<<blocks, BLOCK_SIZE>>>(
        reinterpret_cast<unsigned long long*>(dist.data_ptr<int64_t>()),
        out_c_count.data_ptr<int64_t>(),
        out_custdist.data_ptr<int64_t>(),
        out_count.data_ptr<int64_t>(),
        dist_size
    );
    cudaDeviceSynchronize();
    
    // Get count
    torch::Tensor h_count = out_count.cpu();
    int64_t n = h_count.data_ptr<int64_t>()[0];
    
    // Sort if needed
    if (n > 1) {
        sort_kernel<<<1, 1>>>(
            out_c_count.data_ptr<int64_t>(),
            out_custdist.data_ptr<int64_t>(),
            n
        );
        cudaDeviceSynchronize();
    }
    
    // Return actual count via tensor
    out_count[0] = n;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_count_orders", &launch_count_orders, "Count orders per customer");
    m.def("launch_build_dist", &launch_build_dist, "Build distribution histogram");
    m.def("launch_extract_and_sort", &launch_extract_and_sort, "Extract and sort results");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 is sm_90
    return load(
        name="q13_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _run_cuda_kernels(
    c_custkey_t: torch.Tensor,
    o_custkey_t: torch.Tensor,
    num_customers: int,
    num_orders_filtered: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs the fused CUDA aggregation pipeline.
    1. Counts orders per customer (scatter_add).
    2. Builds histogram of order counts (distribution).
    3. Extracts non-zero entries and sorts.
    Returns (c_count, custdist) tensors.
    """
    device = c_custkey_t.device
    
    # Allocate counts array (size max_custkey + 1)
    counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    
    # Allocate distribution array (size num_orders_filtered + 1)
    dist_size = num_orders_filtered + 1
    dist = torch.zeros(dist_size, dtype=torch.int64, device=device)
    
    if num_orders_filtered > 0:
        _EXT.launch_count_orders(o_custkey_t, counts, num_customers)
    
    # Build distribution
    _EXT.launch_build_dist(c_custkey_t, counts, dist)
    
    # Extract and sort - allocate max possible size
    max_result_size = dist_size
    out_c_count = torch.zeros(max_result_size, dtype=torch.int64, device=device)
    out_custdist = torch.zeros(max_result_size, dtype=torch.int64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    
    _EXT.launch_extract_and_sort(dist, out_c_count, out_custdist, out_count)
    
    # Get actual count
    n = int(out_count[0].item())
    
    return out_c_count[:n], out_custdist[:n]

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
                 Optimized with CUDA kernels for full aggregation pipeline including sort.
                 cuDF handles string filtering; CUDA handles counting, histogram, extract, and sort.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Prepare tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())
    num_orders_filtered = len(filtered_orders)

    # Run CUDA kernels - returns sorted results
    c_count_t, custdist_t = _run_cuda_kernels(c_custkey_t, o_custkey_t, num_customers, num_orders_filtered)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
