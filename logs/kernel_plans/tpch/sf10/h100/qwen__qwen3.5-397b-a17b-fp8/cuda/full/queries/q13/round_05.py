import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define HASH_BITS 20
#define HASH_SIZE (1 << HASH_BITS)

__device__ __forceinline__ unsigned int hash_func(int64_t key) {
    key = (~key) + (key << 18);
    key = key ^ (key >> 31);
    key = key * 21;
    key = key ^ (key >> 11);
    key = key + (key << 6);
    key = key ^ (key >> 22);
    return (unsigned int)(key & (HASH_SIZE - 1));
}

__global__ void count_orders_kernel(
    const int64_t* __restrict__ o_custkey,
    int64_t* __restrict__ customer_counts,
    int64_t n_orders,
    int64_t num_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        int64_t custkey = o_custkey[idx];
        if (custkey >= 1 && custkey <= num_customers) {
            atomicAdd(&customer_counts[custkey], 1LL);
        }
    }
}

__global__ void build_distribution_kernel(
    const int64_t* __restrict__ c_custkey,
    const int64_t* __restrict__ customer_counts,
    int64_t* __restrict__ dist_histogram,
    int64_t n_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t custkey = c_custkey[idx];
        if (custkey >= 1) {
            int64_t count = customer_counts[custkey];
            atomicAdd(&dist_histogram[count], 1LL);
        }
    }
}

std::vector<torch::Tensor> q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey,
    int64_t num_customers
) {
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64);
    
    if (!c_custkey.is_cuda()) c_custkey = c_custkey.cuda();
    if (!o_custkey.is_cuda()) o_custkey = o_custkey.cuda();
    c_custkey = c_custkey.contiguous();
    o_custkey = o_custkey.contiguous();
    
    int64_t n_customers = c_custkey.numel();
    int64_t n_orders = o_custkey.numel();
    
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    
    // Allocate customer counts array (1-indexed)
    auto customer_counts = torch::zeros({num_customers + 1}, options);
    
    // Kernel 1: Count orders per customer
    int blocks_orders = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    count_orders_kernel<<<blocks_orders, BLOCK_SIZE>>>(
        o_custkey.data_ptr<int64_t>(),
        customer_counts.data_ptr<int64_t>(),
        n_orders,
        num_customers
    );
    cudaDeviceSynchronize();
    
    // Allocate distribution histogram (max count = n_orders)
    auto dist_histogram = torch::zeros({n_orders + 1}, options);
    
    // Kernel 2: Build distribution histogram
    int blocks_customers = (n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE;
    build_distribution_kernel<<<blocks_customers, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        customer_counts.data_ptr<int64_t>(),
        dist_histogram.data_ptr<int64_t>(),
        n_customers
    );
    cudaDeviceSynchronize();
    
    // Extract non-zero histogram entries on host
    auto hist_cpu = dist_histogram.cpu();
    auto hist_ptr = hist_cpu.data_ptr<int64_t>();
    
    std::vector<int64_t> unique_counts_vec;
    std::vector<int64_t> custdist_vec;
    
    for (int64_t i = 0; i <= n_orders; i++) {
        if (hist_ptr[i] > 0) {
            unique_counts_vec.push_back(i);
            custdist_vec.push_back(hist_ptr[i]);
        }
    }
    
    auto unique_counts = torch::from_blob(
        unique_counts_vec.data(),
        {(int64_t)unique_counts_vec.size()},
        torch::kInt64
    ).clone();
    
    auto custdist = torch::from_blob(
        custdist_vec.data(),
        {(int64_t)custdist_vec.size()},
        torch::kInt64
    ).clone();
    
    return {unique_counts, custdist};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 Customer Distribution (CUDA)");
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

def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes customer order count distribution using CUDA kernels.
    Kernel 1: Count orders per customer via atomicAdd
    Kernel 2: Build distribution histogram directly
    This avoids intermediate scatter_add and unique operations.
    """
    if not c_custkey.is_cuda:
        c_custkey = c_custkey.cuda()
    if not o_custkey_filtered.is_cuda:
        o_custkey_filtered = o_custkey_filtered.cuda()
    if not c_custkey.is_contiguous():
        c_custkey = c_custkey.contiguous()
    if not o_custkey_filtered.is_contiguous():
        o_custkey_filtered = o_custkey_filtered.contiguous()
    
    unique_counts, custdist = _EXT.q13_launcher(c_custkey, o_custkey_filtered, num_customers)
    
    # ORDER BY custdist DESC, c_count DESC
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
                 Optimized with 2 CUDA kernels: order counting + distribution histogram.
                 cuDF handles string filtering; CUDA handles integer aggregation with atomics.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    regex_pattern = comment_pattern.replace("%", ".*")
    mask = ~df_orders["o_comment"].str.contains(regex_pattern, regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
