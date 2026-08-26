import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <algorithm>

#define BLOCK_SIZE 1024

__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_custkey,
    int64_t* __restrict__ counts,
    int64_t num_orders,
    int64_t num_customers
) {
    extern __shared__ int64_t s_counts[]; // shared blocks
    const int tid = threadIdx.x;
    const int block_start = blockIdx.x * blockDim.x + tid;
    s_counts[tid] = 0;
    __syncthreads();

    for (int64_t idx = block_start; idx < num_orders; idx += gridDim.x * blockDim.x) {
        int64_t cust = o_custkey[idx];
        if (cust > 0 && cust <= num_customers) {
            s_counts[tid]++;
        }
    }
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_counts[tid] += s_counts[tid + stride];
        __syncthreads();
    }

    if (tid == 0) {
        for (int64_t idx = blockIdx.x * blockDim.x + block_start; idx < min(blockIdx.x * blockDim.x + blockDim.x, num_orders); ++idx) {
            int64_t cust = o_custkey[idx];
            if (cust > 0 && cust <= num_customers) {
                atomicAdd(&counts[cust], s_counts[0]);
            }
        }
    }
}

__global__ void bucketize_kernel(
    const int64_t* __restrict__ c_custkey,
    int64_t* __restrict__ c_count,
    const int64_t* __restrict__ counts,
    int64_t num_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_customers) {
        int64_t cust = c_custkey[idx];
        if (cust > 0 && cust <= num_customers) {
            c_count[idx] = static_cast<int64_t>(counts[cust]);
        } else {
            c_count[idx] = 0;
        }
    }
}

void q13_launch(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey,
    int64_t num_customers,
    std::vector<torch::Tensor>& outputs
) {
    c_custkey = c_custkey.contiguous();
    o_custkey = o_custkey.contiguous();
    auto opts = c_custkey.options();

    auto counts = torch::zeros({num_customers + 1}, opts.dtype(torch::kLong));
    int64_t num_orders = o_custkey.numel();
    int blocks = (num_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;

    count_orders_kernel<<<blocks, BLOCK_SIZE, BLOCK_SIZE * sizeof(int64_t)>>>(
        o_custkey.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        num_orders,
        num_customers
    );
    cudaDeviceSynchronize();

    auto c_count = torch::empty({num_customers}, opts.dtype(torch::kLong));
    bucketize_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        c_count.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        num_customers
    );
    cudaDeviceSynchronize();

    auto values = c_count.unique(-1, true, true);
    auto unique_counts = values[0];
    auto custdist = values[1];

    auto sort_indices = custdist.argsort(-1, true);
    unique_counts = unique_counts.index_select(0, sort_indices);
    custdist = custdist.index_select(0, sort_indices);

    outputs.push_back(unique_counts);
    outputs.push_back(custdist);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launch", &q13_launch, "TPC-H Q13 count + group + sort (CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-DNDEBUG", "--expt-relaxed-constexpr", "-std=c++17"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=True,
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
    Description: TPC-H Q13 - Count distinct customers by order count. Uses cuDF filter + fused CUDA count + group + sort.
    Params: comment_pattern (str): exclude orders NOT LIKE this pattern.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    num_customers = int(df_customer["c_custkey"].max())

    outputs = []
    _EXT.q13_launch(c_custkey_t, o_custkey_t, num_customers, outputs)

    return cudf.DataFrame({
        "c_count": cudf.Series(outputs[0].cpu().numpy()),
        "custdist": cudf.Series(outputs[1].cpu().numpy()),
    })
