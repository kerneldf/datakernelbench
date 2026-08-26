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

#define BLOCK_SIZE 1024

__global__ void build_histogram(
    const int64_t* __restrict__ keys,
    int64_t n,
    int64_t* __restrict__ hist
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int64_t k = keys[idx];
        atomicAdd((unsigned long long*)&hist[k], 1ULL);
    }
}

__global__ void gather_counts(
    const int64_t* __restrict__ custkeys,
    const int64_t* __restrict__ hist,
    int64_t* __restrict__ out,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = hist[custkeys[idx]];
    }
}

__global__ void build_group_hist(
    const int64_t* __restrict__ counts,
    int64_t* __restrict__ hist,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int64_t c = counts[idx];
        atomicAdd((unsigned long long*)&hist[c], 1ULL);
    }
}

__global__ void max_reduce(
    const int64_t* __restrict__ data,
    int64_t* __restrict__ out,
    int64_t n
) {
    __shared__ int64_t smax[BLOCK_SIZE];
    int64_t tid = threadIdx.x;
    int64_t idx = blockIdx.x * BLOCK_SIZE + tid;
    
    int64_t val = 0;
    if (idx < n) {
        val = data[idx];
    }
    smax[tid] = val;
    __syncthreads();
    
    for (int s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s) {
            if (smax[tid+s] > smax[tid]) smax[tid] = smax[tid+s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMax((unsigned long long*)out, (unsigned long long)smax[0]);
    }
}

torch::Tensor q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey_filtered,
    int64_t num_customers
) {
    c_custkey = c_custkey.contiguous();
    o_custkey_filtered = o_custkey_filtered.contiguous();
    
    int64_t n_cust = c_custkey.size(0);
    int64_t n_orders = o_custkey_filtered.size(0);
    
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    
    // Allocate histogram for order counts
    auto order_hist = torch::zeros({num_customers + 1}, opts);
    
    // Build order count histogram
    int blocks = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    build_histogram<<<blocks, BLOCK_SIZE>>>(
        o_custkey_filtered.data_ptr<int64_t>(),
        n_orders,
        order_hist.data_ptr<int64_t>()
    );
    
    // Gather counts for customers
    auto c_count = torch::zeros({n_cust}, opts);
    blocks = (n_cust + BLOCK_SIZE - 1) / BLOCK_SIZE;
    gather_counts<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        order_hist.data_ptr<int64_t>(),
        c_count.data_ptr<int64_t>(),
        n_cust
    );
    
    // Find max c_count using parallel reduction
    auto d_max = torch::zeros({1}, opts);
    blocks = (n_cust + BLOCK_SIZE - 1) / BLOCK_SIZE;
    max_reduce<<<blocks, BLOCK_SIZE>>>(
        c_count.data_ptr<int64_t>(),
        d_max.data_ptr<int64_t>(),
        n_cust
    );
    // Then reduce partial maxima (single block)
    if (blocks > 1) {
        auto d_max2 = torch::zeros({1}, opts);
        max_reduce<<<1, BLOCK_SIZE>>>(
            d_max.data_ptr<int64_t>(),
            d_max2.data_ptr<int64_t>(),
            blocks
        );
        d_max = d_max2;
    }
    
    int64_t max_count = d_max.item<int64_t>();
    
    // Build group histogram
    auto group_hist = torch::zeros({max_count + 1}, opts);
    build_group_hist<<<(n_cust + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
        c_count.data_ptr<int64_t>(),
        group_hist.data_ptr<int64_t>(),
        n_cust
    );
    
    // Collect results on CPU and sort
    auto group_hist_cpu = group_hist.cpu();
    auto gh_acc = group_hist_cpu.accessor<int64_t, 1>();
    
    std::vector<std::pair<int64_t, int64_t>> results;
    for (int64_t i = 0; i <= max_count; i++) {
        int64_t d = gh_acc[i];
        if (d > 0) {
            results.emplace_back(i, d);
        }
    }
    
    // Sort by count DESC, then c_count DESC
    std::sort(results.begin(), results.end(),
        [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first > b.first;
        });
    
    // Build output tensors
    int64_t n = results.size();
    auto c_count_out = torch::zeros({n}, opts);
    auto custdist_out = torch::zeros({n}, opts);
    
    for (int64_t i = 0; i < n; i++) {
        c_count_out[i] = results[i].first;
        custdist_out[i] = results[i].second;
    }
    
    return torch::cat({c_count_out.unsqueeze(1), custdist_out.unsqueeze(1)}, 1);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q13_")
    cu_path = os.path.join(tmpdir, "_q13.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q13_cuda",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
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
    Description: TPC-H Q13 - Customer distribution.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]
    
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].values.get(),
        dtype=torch.int64,
        device='cuda'
    )
    
    o_custkey_t = torch.as_tensor(
        filtered_orders["o_custkey"].values.get(),
        dtype=torch.int64,
        device='cuda'
    )
    
    max_custkey = int(df_customer["c_custkey"].max())
    result = _EXT.q13_launcher(c_custkey_t, o_custkey_t, max_custkey)
    
    return cudf.DataFrame({
        "c_count": result[:, 0].cpu().numpy(),
        "custdist": result[:, 1].cpu().numpy(),
    })
