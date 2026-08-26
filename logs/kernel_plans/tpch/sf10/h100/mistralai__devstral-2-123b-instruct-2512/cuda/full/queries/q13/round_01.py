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
    __shared__ int64_t count_per_cust[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int64_t fid = threadIdx.x; fid < BLOCK_SIZE; fid += blockDim.x) count_per_cust[fid] = 0;
    __syncthreads();

    int64_t start = idx;
    for (int64_t os = start; os < num_orders; os += blockDim.x * gridDim.x) {
        if (os < num_orders) {
            int64_t cust = o_custkey_ptr[os];
            if (cust <= num_customers) {
                int64_t cnt = atomicAdd(&order_counts_ptr[cust], 1);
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
        c_count_ptr[idx] = (cust <= num_customers) ? order_counts_ptr[cust] : 0;
    }
}

__global__ void group_and_order_kernel(
    const int64_t* __restrict__ c_count_ptr,
    int64_t* __restrict__ unique_counts_ptr,
    int64_t* __restrict__ custdist_ptr,
    int64_t* __restrict__ indices_ptr,
    int64_t max_possible_unique,
    int64_t num_customers
) {
    extern __shared__ int64_t sdata[]; // shared between threads in block
    int64_t my_cache_ind = threadIdx.x;
    int64_t my_cache_val = threadIdx.x + blockDim.x;
    for (int64_t ind = threadIdx.x * gridDim.x * blockDim.x + blockIdx.x * blockDim.x;
         ind < num_customers; ind += blockDim.x * gridDim.x * blockDim.x) {
        int64_t val = c_count_ptr[ind];
        int64_t* shared_counts = sdata;
        int64_t* shared_indices = sdata + blockDim.x;
        shared_counts[my_cache_ind] = val;
        shared_indices[my_cache_ind] = ind;
        __syncthreads();
        int64_t lo = 0, hi = blockDim.x - 1;
        for (; lo <= hi; ) {
            int64_t mid = (lo + hi) / 2;
            int64_t b_val = shared_counts[mid];
            if (b_val == val) break;
            if (b_val < val) lo = mid + 1;
            else hi = mid - 1;
        }
        if (threadIdx.x == 0) {
            for (int64_t ind_blk = 0; ind_blk < blockDim.x; ++ind_blk) {
                int64_t v = shared_counts[ind_blk];
                if (v >= 0) atomicAdd(&custdist_ptr[v], 1);
            }
        }
    }
}

__global__ void unique_kernel(
    const int64_t* __restrict__ custdist_ptr,
    int64_t* __restrict__ unique_counts_ptr,
    int64_t max_custdist
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < max_custdist && custdist_ptr[idx] > 0) {
        int64_t dest = atomicAdd(&unique_counts_ptr[max_custdist], 1);
        unique_counts_ptr[dest] = idx;
    }
}

void q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey,
    int64_t num_customers,
    std::vector<torch::Tensor>& outputs
) {
    const int64_t num_orders = o_custkey.numel();
    TORCH_CHECK(c_custkey.scalar_type() == torch::kLong);
    TORCH_CHECK(o_custkey.scalar_type() == torch::kLong);
    auto opts = c_custkey.options();
    c_custkey = c_custkey.contiguous();
    o_custkey = o_custkey.contiguous();
    auto order_counts = torch::zeros({num_customers + 1}, opts.dtype(torch::kLong));
    auto c_count = torch::zeros_like(c_custkey);
    auto custdist = torch::zeros({num_customers + 1}, opts.dtype(torch::kLong));
    auto unique_counts = torch::zeros({num_customers + 2}, opts.dtype(torch::kLong));

    int blocks = (num_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q13_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        o_custkey.data_ptr<int64_t>(),
        order_counts.data_ptr<int64_t>(),
        num_customers,
        num_orders
    );
    blocks = (num_customers + BLOCK_SIZE - 1) / BLOCK_SIZE;
    bucketize_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        order_counts.data_ptr<int64_t>(),
        c_count.data_ptr<int64_t>(),
        num_customers
    );
    int64_t shmem = 2 * BLOCK_SIZE * sizeof(int64_t);
    blocks = (num_customers + BLOCK_SIZE * BLOCK_SIZE - 1) / (BLOCK_SIZE * BLOCK_SIZE);
    group_and_order_kernel<<<blocks, BLOCK_SIZE, shmem>>>(
        c_count.data_ptr<int64_t>(),
        unique_counts.data_ptr<int64_t>(),
        custdist.data_ptr<int64_t>(),
        c_count.data_ptr<int64_t>(),
        num_customers,
        num_customers
    );
    blocks = (num_customers + BLOCK_SIZE - 1) / BLOCK_SIZE;
    unique_kernel<<<blocks, BLOCK_SIZE>>>(
        custdist.data_ptr<int64_t>(),
        unique_counts.data_ptr<int64_t>(),
        num_customers
    );
    outputs.push_back(unique_counts);
    outputs.push_back(custdist);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 CUDA launcher");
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

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    num_customers = int(df_customer["c_custkey"].max())

    outputs = []
    _EXT.q13_launcher(c_custkey_t, o_custkey_t, num_customers, outputs)

    unique_counts_t = outputs[0][1:-2]
    custdist_t = outputs[1][1:-1][unique_counts_t.to(torch.int64).cpu()]

    order = torch.argsort(custdist_t, descending=True, stable=True)
    unique_counts_ord_t = unique_counts_t[0 : custdist_t.size(0)][order]
    custdist_ord_t = custdist_t[order]

    return cudf.DataFrame({
        "c_count": unique_counts_ord_t,
        "custdist": custdist_ord_t,
    })
