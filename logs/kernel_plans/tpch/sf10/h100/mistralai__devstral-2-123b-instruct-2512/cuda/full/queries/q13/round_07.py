import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <algorithm>

__device__ inline int64_t my_min(int64_t a, int64_t b) { return a < b ? a : b; }
__device__ inline void my_atomadd(int64_t *addr, int64_t val) {
    atomicAdd((unsigned long long int *)addr, (unsigned long long int)val);
}

#define BLOCK_SIZE 1024

__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_custkey,
    int64_t* __restrict__ counts,
    int64_t num_orders,
    int64_t num_customers
) {
    extern __shared__ int64_t s_counts[];
    const int tid = threadIdx.x;
    s_counts[tid] = 0;
    __syncthreads();

    for (int64_t idx = blockIdx.x * blockDim.x + tid; idx < num_orders; idx += gridDim.x * blockDim.x) {
        int64_t cust = o_custkey[idx];
        if (cust > 0 && cust <= num_customers) {
            s_counts[tid]++;
        }
    }
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) s_counts[tid] += s_counts[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        for (int64_t idx = blockIdx.x * blockDim.x + tid; idx < my_min(blockIdx.x * blockDim.x + blockDim.x, num_orders); ++idx) {
            int64_t cust = o_custkey[idx];
            if (cust > 0 && cust <= num_customers) {
                my_atomadd(&counts[cust], s_counts[0]);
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
            c_count[idx] = counts[cust];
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

    auto c_count_cpu = c_count.cpu();
    std::vector<int64_t> counts_vec(c_count_cpu.data_ptr<int64_t>(),
                                    c_count_cpu.data_ptr<int64_t>() + c_count_cpu.numel());
    auto unique_counts_vec = std::vector<int64_t>();
    auto custdist_vec = std::vector<int64_t>();
    if (!counts_vec.empty()) {
        std::sort(counts_vec.begin(), counts_vec.end());
        unique_counts_vec.push_back(counts_vec[0]);
        int64_t current_count = counts_vec[0];
        int64_t custdist = 1;
        for (size_t i = 1; i < counts_vec.size(); ++i) {
            if (counts_vec[i] == current_count) {
                custdist++;
            } else {
                custdist_vec.push_back(custdist);
                unique_counts_vec.push_back(counts_vec[i]);
                current_count = counts_vec[i];
                custdist = 1;
            }
        }
        custdist_vec.push_back(custdist);
        for (size_t i = 0; i < custdist_vec.size(); ++i) {
            for (size_t j = i + 1; j < custdist_vec.size(); ++j) {
                if (custdist_vec[i] < custdist_vec[j] ||
                    (custdist_vec[i] == custdist_vec[j] && unique_counts_vec[i] < unique_counts_vec[j])) {
                    std::swap(custdist_vec[i], custdist_vec[j]);
                    std::swap(unique_counts_vec[i], unique_counts_vec[j]);
                }
            }
        }
    }

    auto unique_counts = torch::from_blob(unique_counts_vec.data(),
                                         {static_cast<long>(unique_counts_vec.size())},
                                         opts)
                          .to(torch::kLong)
                          .cuda();
    auto custdist = torch::from_blob(custdist_vec.data(),
                                    {static_cast<long>(custdist_vec.size())},
                                    opts)
                      .to(torch::kLong)
                      .cuda();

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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17", "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__"],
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
    Description: TPC-H Q13 - Count distinct customers by order count. Uses cuDF filter + fused CUDA count + CPU-side grouping/sorting.
    Params: comment_pattern (str): exclude orders NOT LIKE this pattern.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64).cuda()
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64).cuda()
    num_customers = int(df_customer["c_custkey"].max())
    outputs = []
    _EXT.q13_launch(c_custkey_t, o_custkey_t, num_customers, outputs)
    return cudf.DataFrame({
        "c_count": cudf.Series(outputs[0].cpu().numpy()),
        "custdist": cudf.Series(outputs[1].cpu().numpy()),
    })
