import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>
#include <cached>

#define BLOCK_SIZE 1024

__global__ void order_count_kernel(
    const int64_t* __restrict__ o_custkey,
    int64_t* __restrict__ counts,
    size_t num_orders,
    size_t num_customers
) {
    __shared__ int64_t local_counts[BLOCK_SIZE];
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tid = threadIdx.x;

    local_counts[tid] = 0;
    __syncthreads();

    for (size_t i = idx; i < num_orders; i += blockDim.x * gridDim.x) {
        int64_t cust = o_custkey[i];
        if (cust > 0 && cust <= static_cast<int64_t>(num_customers)) {
            local_counts[tid]++;
        }
    }
    __syncthreads();

    for (size_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            local_counts[tid] += local_counts[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (size_t i = blockIdx.x * blockDim.x; i < min((blockIdx.x + 1) * blockDim.x, num_orders); ++i) {
            int64_t cust = o_custkey[i];
            if (cust > 0 && cust <= static_cast<int64_t>(num_customers)) {
                counts[cust] += local_counts[0];
            }
        }
    }
}

void q13_launch(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey_filtered,
    int64_t num_customers,
    torch::Tensor& unique_counts_out,
    torch::Tensor& custdist_out
) {
    c_custkey = c_custkey.contiguous();
    o_custkey_filtered = o_custkey_filtered.contiguous();
    unique_counts_out = torch::empty({1}, c_custkey.options());
    custdist_out = torch::empty({1}, c_custkey.options());

    auto order_counts = torch::zeros({num_customers + 1}, c_custkey.options().dtype(torch::kLong));
    auto temp_counts = torch::zeros({BLOCK_SIZE}, c_custkey.options().dtype(torch::kLong));

    const size_t num_orders = o_custkey_filtered.numel();
    const size_t blocks = (num_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;

    order_count_kernel<<<blocks, BLOCK_SIZE>>>(
        o_custkey_filtered.data_ptr<int64_t>(),
        order_counts.data_ptr<int64_t>(),
        num_orders,
        num_customers
    );
    cudaDeviceSynchronize();

    auto c_count = torch::empty_like(c_custkey);
    auto c_custkey_cnt = c_custkey.to(torch::kLong);
    c_count.copy_(order_counts.index({c_custkey_cnt}));

    auto values = c_count.unique();
    auto unique_counts = values[0];
    auto counts = values[1];

    auto indices = counts.argsort(-1, true);
    unique_counts = unique_counts.index_select(0, indices);
    counts = counts.index_select(0, indices);

    unique_counts_out = unique_counts;
    custdist_out = counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launch", &q13_launch, "TPC-H Q13 count and distribution (CUDA)");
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
    Description: Optimized TPC-H Q13 using CUDA. Filters orders via cuDF, counts in fused CUDA kernel, groups/sorts via torch.
    Params: comment_pattern (str): pattern to exclude.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    num_customers = int(df_customer["c_custkey"].max())

    unique_counts = torch.empty({1}, dtype=torch.int64, device=c_custkey_t.device)
    custdist = torch.empty({1}, dtype=torch.int64, device=c_custkey_t.device)
    _EXT.q13_launch(c_custkey_t, o_custkey_t, num_customers, unique_counts, custdist)

    return cudf.DataFrame({
        "c_count": unique_counts.cpu().numpy(),
        "custdist": custdist.cpu().numpy(),
    })
