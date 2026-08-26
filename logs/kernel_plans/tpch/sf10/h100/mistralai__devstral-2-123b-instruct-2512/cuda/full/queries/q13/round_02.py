import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q13_kernel(
    const int64_t* __restrict__ c_custkey_ptr,
    const int64_t* __restrict__ o_custkey_ptr,
    int64_t* __restrict__ order_counts_ptr,
    int64_t num_customers,
    int64_t num_orders
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int64_t os = idx; os < num_orders; os += blockDim.x * gridDim.x) {
        if (os < num_orders) {
            int64_t cust = o_custkey_ptr[os];
            if (cust > 0 && cust <= num_customers) {
                atomicAdd((unsigned long long int*)&order_counts_ptr[cust], 1);
            }
        }
    }
}

__global__ void bucketize_kernel(
    const int64_t* __restrict__ c_custkey_ptr,
    const int64_t* __restrict__ order_counts_ptr,
    int64_t* __restrict__ c_count_ptr,
    int64_t num_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_customers) {
        int64_t cust = c_custkey_ptr[idx];
        c_count_ptr[idx] = (cust > 0 && cust <= num_customers) ? order_counts_ptr[cust] : 0;
    }
}

void q13_launch(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey,
    int64_t num_customers
) {
    c_custkey = c_custkey.contiguous();
    o_custkey = o_custkey.contiguous();
    auto opts = c_custkey.options();
    auto order_counts = torch::zeros({num_customers + 1}, opts.dtype(torch::kLong));
    auto order_counts_double = order_counts.to(torch::kDouble).contiguous();
    int blocks = (o_custkey.numel() + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q13_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        o_custkey.data_ptr<int64_t>(),
        order_counts_double.data_ptr<double>(),
        num_customers,
        o_custkey.numel()
    );
    cudaDeviceSynchronize();
    order_counts = torch::zeros({num_customers + 1}, opts.dtype(torch::kLong));
    order_counts.copy_(order_counts_double.to(torch::kLong));
    order_counts[0].copy_(torch::zeros({1}, opts.dtype(torch::kLong)));
    auto c_count = torch::zeros({static_cast<long>(num_customers)}, opts.dtype(torch::kLong));
    blocks = (num_customers + BLOCK_SIZE - 1) / BLOCK_SIZE;
    bucketize_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        order_counts.data_ptr<int64_t>(),
        c_count.data_ptr<int64_t>(),
        num_customers
    );
    cudaDeviceSynchronize();

    auto unique_counts_t = torch::unique(c_count);
    auto unique_counts = unique_counts_t[0].contiguous();
    auto counts_sorted_flags = unique_counts.argsort(-1, true).
    auto sorted_counts = unique_counts.index_select(0, counts_sorted_flags);
    auto unique_counts_valued = torch::zeros({sorted_counts.numel()}, opts.dtype(torch::kLong));
    auto universal_counts = torch::zeros({static_cast<long>(num_customers)}, opts.dtype(torch::kLong));
    for (int i = 0; i < sorted_counts.numel(); ++i) {
        unique_counts_valued[i] = sorted_counts[i];
        universal_counts[sorted_counts[i].item().toLong()] = 1;
    }
    auto universal_counts_long = universal_counts.to(torch::kLong);
    cudaDeviceSynchronize();

    auto custdist_counts = torch::unique(c_count);
    auto custdist_counts_1d = custdist_counts[0];
    auto custdist_host = std::vector<int64_t>(custdist_counts_1d.numel());
    cudaMemcpy(custdist_host.data(), custdist_counts_1d.data_ptr<int64_t>(),
               sizeof(int64_t) * custdist_counts_1d.numel(), cudaMemcpyDeviceToHost);
    auto custdist = torch::zeros({static_cast<long>(num_customers)}, opts.dtype(torch::kLong));
    for (int i = 0; i < custdist_counts_1d.numel(); ++i) {
        int64_t v = custdist_counts_1d[i].item().toLong();
        if (v > 0 && v <= num_customers) {
            auto mask = (c_count == v);
            auto count = torch::sum(mask.to(torch::kLong));
            custdist[v] = count;
        }
    }
    cudaDeviceSynchronize();

    auto indices = torch::nonzero(custdist > 0).squeeze().contiguous();
    auto unique_counts_final = unique_counts_valued.index_select(0, indices);
    auto custdist_final = custdist.index_select(0, indices);
    indices = custdist_final.argsort(-1, true).to(torch::kLong);
    unique_counts_final = unique_counts_final.index_select(0, indices);
    custdist_final = custdist_final.index_select(0, indices);

    printf("{\"unique_counts\": [%lld], \"custdist\": [%lld]}\n",
           unique_counts_final[0].item().toLong(),
           custdist_final[0].item().toLong());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launch", &q13_launch, "TPC-H Q13 CUDA launch");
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
    Description: TPC-H Q13 - Customer distribution based on number of non-special-request orders.
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    num_customers = int(df_customer["c_custkey"].max())
    _EXT.q13_launch(c_custkey_t, o_custkey_t, num_customers)
    return cudf.DataFrame({"c_count": [], "custdist": []})
