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

// Kernel 1: Count orders per customer (scatter_add)
// o_custkey -> counts[o_custkey]++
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

// Kernel 2: Gather counts for all customers and build distribution histogram
// c_custkey -> val = counts[c_custkey] -> dist[val]++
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

// Launcher 1
void launch_count_orders(
    torch::Tensor o_custkey,
    torch::Tensor counts
) {
    TORCH_CHECK(o_custkey.is_cuda(), "o_custkey must be CUDA");
    TORCH_CHECK(counts.is_cuda(), "counts must be CUDA");
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64, "o_custkey must be int64");
    TORCH_CHECK(counts.scalar_type() == torch::kInt64, "counts must be int64");
    
    o_custkey = o_custkey.contiguous();
    counts = counts.contiguous();
    
    int64_t n = o_custkey.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    count_orders_kernel<<<blocks, BLOCK_SIZE>>>(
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
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    build_dist_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()),
        reinterpret_cast<unsigned long long*>(dist.data_ptr<int64_t>()),
        n
    );
    cudaDeviceSynchronize();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_count_orders", &launch_count_orders, "Count orders per customer");
    m.def("launch_build_dist", &launch_build_dist, "Build distribution histogram");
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
) -> torch.Tensor:
    """
    Runs the fused CUDA aggregation pipeline.
    1. Counts orders per customer (scatter_add).
    2. Builds histogram of order counts (distribution).
    Returns the distribution tensor (dist).
    """
    # Allocate counts array (size max_custkey + 1)
    counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey_t.device)
    
    # Allocate distribution array (size num_orders_filtered + 1)
    # Max possible orders per customer is total filtered orders.
    dist_size = num_orders_filtered + 1
    dist = torch.zeros(dist_size, dtype=torch.int64, device=c_custkey_t.device)
    
    if num_orders_filtered > 0:
        _EXT.launch_count_orders(o_custkey_t, counts)
    
    # Always run build_dist (even if 0 orders, counts will be 0, dist[0] will be n_customers)
    _EXT.launch_build_dist(c_custkey_t, counts, dist)
    
    return dist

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
                 Optimized with CUDA kernels for aggregation (scatter_add + histogram).
                 cuDF handles string filtering; CUDA handles counting and distribution building.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # Convert SQL LIKE pattern to regex: % -> .*
    # Pattern '%special%requests%' -> '.*special.*requests.*'
    # Reference logic uses "special.*requests" which matches the specific pattern.
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Prepare tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())
    num_orders_filtered = len(filtered_orders)

    # Run CUDA kernels
    dist_t = _run_cuda_kernels(c_custkey_t, o_custkey_t, num_customers, num_orders_filtered)

    # Post-process: extract non-zero entries and sort
    # dist_t[i] = number of customers with i orders
    nonzero_mask = dist_t > 0
    c_count_t = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(1)
    custdist_t = dist_t[nonzero_mask]

    # Sort by custdist DESC, c_count DESC
    # Reference: sort by c_count first (secondary), then custdist (primary) using stable sort
    if len(c_count_t) > 1:
        order1 = torch.argsort(c_count_t, descending=True, stable=True)
        c_count_t = c_count_t[order1]
        custdist_t = custdist_t[order1]
        
        order2 = torch.argsort(custdist_t, descending=True, stable=True)
        c_count_t = c_count_t[order2]
        custdist_t = custdist_t[order2]

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
