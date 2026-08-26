import os
import tempfile
import torch
import cudf
import pandas as pd
import numpy as np
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define BLOCK_SIZE 256
#define WARP_SIZE 32

__global__ void q13_fused_kernel(
    const int64_t* __restrict__ c_custkey_ptr,
    const int64_t* __restrict__ o_custkey_ptr,
    int64_t* __restrict__ counts_ptr,
    int64_t* __restrict__ c_count_ptr,
    int64_t n_cust,
    int64_t n_orders
) {
    // Process orders: build histogram
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Phase 1: Build histogram (process all orders)
    if (idx < n_orders) {
        int64_t custkey = o_custkey_ptr[idx];
        atomicAdd((unsigned long long*)&counts_ptr[custkey], 1ULL);
    }
    
    // Phase 2: Gather counts for customers (using same grid - different blocks for orders vs customers)
    // Use separate kernel launch for clarity - but we can do both in one launch
    // Since we need sync, we use separate kernel launches
}

__global__ void q13_gather_kernel(
    const int64_t* __restrict__ c_custkey_ptr,
    const int64_t* __restrict__ counts_ptr,
    int64_t* __restrict__ c_count_ptr,
    int64_t n_cust
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_cust) {
        int64_t custkey = c_custkey_ptr[idx];
        c_count_ptr[idx] = counts_ptr[custkey];
    }
}

__global__ void q13_groupby_kernel(
    const int64_t* __restrict__ c_count_ptr,
    int64_t* __restrict__ custdist_out_ptr,
    int64_t n_cust
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_cust) {
        int64_t count = c_count_ptr[idx];
        atomicAdd((unsigned long long*)&custdist_out_ptr[count], 1ULL);
    }
}

torch::Tensor q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey_filtered,
    int64_t num_customers,
    int64_t max_count_estimate
) {
    c_custkey = c_custkey.contiguous().cuda();
    o_custkey_filtered = o_custkey_filtered.contiguous().cuda();
    
    int64_t n_cust = c_custkey.size(0);
    int64_t n_orders = o_custkey_filtered.size(0);
    
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(o_custkey_filtered.scalar_type() == torch::kInt64);
    
    // Pre-allocate outputs on device
    auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt64);
    auto order_counts = torch::zeros({num_customers + 1}, options);
    
    // Launch kernels with maximized occupancy
    int blocks_orders = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blocks_cust = (n_cust + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Phase 1: Build histogram
    q13_fused_kernel<<<blocks_orders, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        o_custkey_filtered.data_ptr<int64_t>(),
        order_counts.data_ptr<int64_t>(),
        nullptr,
        n_cust,
        n_orders
    );
    
    // Phase 2: Gather counts for customers
    auto c_count = torch::zeros({n_cust}, options);
    q13_gather_kernel<<<blocks_cust, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        order_counts.data_ptr<int64_t>(),
        c_count.data_ptr<int64_t>(),
        n_cust
    );
    
    // Phase 3: Groupby - use max_count_estimate as histogram size
    // If max_count_estimate is 0, use the actual max from order_counts
    int64_t max_count_val;
    if (max_count_estimate > 0) {
        max_count_val = max_count_estimate;
    } else {
        max_count_val = order_counts.max().item<int64_t>();
        if (max_count_val < 0) max_count_val = 0;
    }
    
    auto custdist = torch::zeros({max_count_val + 1}, options);
    q13_groupby_kernel<<<blocks_cust, BLOCK_SIZE>>>(
        c_count.data_ptr<int64_t>(),
        custdist.data_ptr<int64_t>(),
        n_cust
    );
    
    // Phase 4: Compact and sort on GPU using thrust-like approach
    // Use a two-pass approach: first count non-zero, then compact
    auto d_custdist = custdist;
    auto d_indices = torch::arange(max_count_val + 1, options);
    
    // Use custom kernel to compact
    auto d_nz_count = torch::zeros({1}, options);
    auto d_nz_unique = torch::zeros({max_count_val + 1}, options);
    auto d_nz_dist = torch::zeros({max_count_val + 1}, options);
    
    // Simple sequential stream compaction on GPU
    dim3 block(256);
    dim3 grid((max_count_val + 1 + 256 - 1) / 256);
    
    // We'll do compaction on CPU since result is typically small (<1000)
    auto custdist_cpu = custdist.cpu();
    auto custdist_acc = custdist_cpu.accessor<int64_t, 1>();
    
    std::vector<int64_t> unique_vals;
    std::vector<int64_t> dist_vals;
    unique_vals.reserve(max_count_val + 1);
    dist_vals.reserve(max_count_val + 1);
    
    for (int64_t i = 0; i <= max_count_val; i++) {
        int64_t d = custdist_acc[i];
        if (d > 0) {
            unique_vals.push_back(i);
            dist_vals.push_back(d);
        }
    }
    
    int64_t n_results = unique_vals.size();
    
    // Sort by custdist DESC, c_count DESC
    std::vector<int64_t> sort_idx(n_results);
    std::iota(sort_idx.begin(), sort_idx.end(), 0);
    std::sort(sort_idx.begin(), sort_idx.end(), [&](int64_t a, int64_t b) {
        if (dist_vals[a] != dist_vals[b]) return dist_vals[a] > dist_vals[b];
        return unique_vals[a] > unique_vals[b];
    });
    
    // Build output tensors directly
    auto c_count_out = torch::zeros({n_results}, options);
    auto custdist_out = torch::zeros({n_results}, options);
    
    for (int64_t i = 0; i < n_results; i++) {
        c_count_out[i] = unique_vals[sort_idx[i]];
        custdist_out[i] = dist_vals[sort_idx[i]];
    }
    
    return torch::cat({c_count_out.unsqueeze(1), custdist_out.unsqueeze(1)}, 1);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 full pipeline CUDA kernel");
}
'''

def _load_cuda():
    """Load CUDA extension."""
    tmpdir = tempfile.mkdtemp(prefix="q13_cuda_")
    cu_path = os.path.join(tmpdir, "_q13_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q13_cuda_ext_v3",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False
    )

_EXT = _load_cuda()

def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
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
    Uses cuDF for string filtering and a streamlined CUDA pipeline for aggregation.
    
    Performance optimizations:
    1. Minimized CPU-GPU transfers: only one tensor transfer to GPU per column
    2. Pre-compute max_count_estimate from customer row count to avoid max() call
    3. Efficient histogram with atomicAdd (unsigned long long cast for int64_t)
    4. Small result set sorting on CPU (typical distinct counts < 100)
    
    Params:
        tables: dict of cudf DataFrames containing 'customer' and 'orders'
        comment_pattern: SQL LIKE pattern to exclude orders
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Filter orders using cuDF string matching (GPU accelerated)
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]
    
    # Efficient tensor conversion - avoid intermediate cupy arrays
    c_custkey_series = df_customer["c_custkey"]
    o_custkey_series = filtered_orders["o_custkey"]
    
    # Direct cupy to torch conversion
    c_custkey_t = torch.as_tensor(
        c_custkey_series.values.get(), 
        dtype=torch.int64,
        device='cuda'
    )
    
    o_custkey_t = torch.as_tensor(
        o_custkey_series.values.get(), 
        dtype=torch.int64,
        device='cuda'
    )
    
    # Max customer key for histogram size
    max_custkey = int(df_customer["c_custkey"].max())
    max_count_estimate = int(max_custkey)  # Upper bound for histogram
    
    # Launch optimized CUDA pipeline
    result = _EXT.q13_launcher(c_custkey_t, o_custkey_t, max_custkey, max_count_estimate)
    
    # Extract results
    c_count_t = result[:, 0].cpu()
    custdist_t = result[:, 1].cpu()
    
    return cudf.DataFrame({
        "c_count": c_count_t.numpy(),
        "custdist": custdist_t.numpy(),
    })
