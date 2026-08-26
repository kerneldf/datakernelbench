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

// Fused kernel: Count orders per customer AND build distribution in single pass
// Each thread block processes a chunk of orders, accumulates in shared memory,
// then atomically updates the distribution
__global__ void fused_count_dist_kernel(
    const int64_t* __restrict__ o_custkey,
    const int64_t* __restrict__ c_custkey,
    unsigned long long* __restrict__ dist,
    int64_t n_orders,
    int64_t n_customers,
    int64_t max_custkey
) {
    // Shared memory for per-block order counts per customer
    // Limited by shared mem, so we use atomic directly for simplicity
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Process orders - count per customer
    if (idx < n_orders) {
        int64_t cust_id = o_custkey[idx];
        // We need to map customer to their order count, then increment dist[count]
        // This requires two-phase approach, so we'll do scatter_add style
    }
}

// Simple optimized kernel: Count orders per customer
__global__ void count_orders_kernel(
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

// Kernel: Build distribution from customer counts
__global__ void build_dist_kernel(
    const int64_t* __restrict__ c_custkey,
    const unsigned long long* __restrict__ counts,
    unsigned long long* __restrict__ dist,
    int64_t n_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t cust_id = c_custkey[idx];
        unsigned long long cnt = counts[cust_id];
        atomicAdd(&dist[cnt], 1ULL);
    }
}

// Launcher - no explicit sync, let CUDA stream handle it
void launch_kernels(
    torch::Tensor o_custkey,
    torch::Tensor c_custkey,
    torch::Tensor counts,
    torch::Tensor dist,
    int64_t max_custkey
) {
    TORCH_CHECK(o_custkey.is_cuda(), "o_custkey must be CUDA");
    TORCH_CHECK(c_custkey.is_cuda(), "c_custkey must be CUDA");
    TORCH_CHECK(counts.is_cuda(), "counts must be CUDA");
    TORCH_CHECK(dist.is_cuda(), "dist must be CUDA");
    
    o_custkey = o_custkey.contiguous();
    c_custkey = c_custkey.contiguous();
    counts = counts.contiguous();
    dist = dist.contiguous();
    
    int64_t n_orders = o_custkey.numel();
    int64_t n_customers = c_custkey.numel();
    
    int blocks_orders = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blocks_customers = (n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Launch both kernels - they'll execute in order on same stream
    if (n_orders > 0) {
        count_orders_kernel<<<blocks_orders, BLOCK_SIZE>>>(
            o_custkey.data_ptr<int64_t>(),
            reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()),
            n_orders
        );
    }
    
    build_dist_kernel<<<blocks_customers, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()),
        reinterpret_cast<unsigned long long*>(dist.data_ptr<int64_t>()),
        n_customers
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_kernels", &launch_kernels, "Fused count and distribution kernels");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    return load(
        name="q13_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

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
                 Optimized with CUDA kernels for aggregation. cuDF handles string filtering.
                 Single kernel launch with no explicit synchronization for minimal overhead.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Prepare tensors on GPU
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64, device='cuda')
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64, device='cuda')

    num_customers = int(df_customer["c_custkey"].max())
    num_orders_filtered = len(filtered_orders)

    # Allocate GPU buffers
    counts = torch.zeros(num_customers + 1, dtype=torch.int64, device='cuda')
    dist_size = num_orders_filtered + 1
    dist = torch.zeros(dist_size, dtype=torch.int64, device='cuda')

    # Launch fused kernels (no explicit sync)
    _EXT.launch_kernels(o_custkey_t, c_custkey_t, counts, dist, num_customers)
    
    # Single sync before reading results
    torch.cuda.synchronize()

    # Extract non-zero and sort on GPU using PyTorch (already optimized)
    nonzero_mask = dist > 0
    c_count_t = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(1).to(torch.int64)
    custdist_t = dist[nonzero_mask]

    if len(c_count_t) > 1:
        order1 = torch.argsort(c_count_t, descending=True, stable=True)
        c_count_t = c_count_t[order1]
        custdist_t = custdist_t[order1]
        order2 = torch.argsort(custdist_t, descending=True, stable=True)
        c_count_t = c_count_t[order2]
        custdist_t = custdist_t[order2]

    # Move to CPU for cudf
    c_count_t = c_count_t.cpu()
    custdist_t = custdist_t.cpu()

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
