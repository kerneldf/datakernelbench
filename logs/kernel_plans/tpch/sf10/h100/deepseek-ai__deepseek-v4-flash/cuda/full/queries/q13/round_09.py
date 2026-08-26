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

__global__ void build_order_hist(const int64_t* __restrict__ keys, int64_t n, int64_t* __restrict__ hist) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd((unsigned long long*)&hist[keys[idx]], 1ULL);
    }
}

__global__ void build_group_hist(const int64_t* __restrict__ custkeys, const int64_t* __restrict__ order_hist, int64_t* __restrict__ group_hist, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int64_t c = order_hist[custkeys[idx]];
        atomicAdd((unsigned long long*)&group_hist[c], 1ULL);
    }
}

torch::Tensor q13_launcher(torch::Tensor c_custkey, torch::Tensor o_custkey_filtered, int64_t num_customers) {
    c_custkey = c_custkey.contiguous();
    o_custkey_filtered = o_custkey_filtered.contiguous();
    int64_t n_cust = c_custkey.size(0);
    int64_t n_orders = o_custkey_filtered.size(0);
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto order_hist = torch::zeros({num_customers + 1}, opts);
    build_order_hist<<<(n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(o_custkey_filtered.data_ptr<int64_t>(), n_orders, order_hist.data_ptr<int64_t>());
    // Group hist size: n_cust+1 is safe upper bound (max orders per customer <= n_cust)
    auto group_hist = torch::zeros({n_cust + 1}, opts);
    build_group_hist<<<(n_cust + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(c_custkey.data_ptr<int64_t>(), order_hist.data_ptr<int64_t>(), group_hist.data_ptr<int64_t>(), n_cust);
    auto gh_cpu = group_hist.cpu();
    auto acc = gh_cpu.accessor<int64_t, 1>();
    std::vector<std::pair<int64_t, int64_t>> results;
    for (int64_t i = 0; i <= n_cust; i++) {
        int64_t d = acc[i];
        if (d > 0) {
            results.emplace_back(i, d);
        }
    }
    std::sort(results.begin(), results.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first > b.first;
    });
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

def run_query(tables: dict[str, cudf.DataFrame], comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
    """
    SQL: SELECT c_count, count(*) AS custdist FROM (SELECT c_custkey, count(o_orderkey) FROM customer LEFT OUTER JOIN orders ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%' GROUP BY c_custkey) AS c_orders (c_custkey, c_count) GROUP BY c_count ORDER BY custdist DESC, c_count DESC;
    Description: TPC-H Q13 - Customer distribution. Uses cuDF for string filtering, fused CUDA histograms for aggregation.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].values.get(), dtype=torch.int64, device='cuda')
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].values.get(), dtype=torch.int64, device='cuda')
    max_custkey = int(df_customer["c_custkey"].max())
    result = _EXT.q13_launcher(c_custkey_t, o_custkey_t, max_custkey)
    return cudf.DataFrame({"c_count": result[:, 0].cpu().numpy(), "custdist": result[:, 1].cpu().numpy()})
