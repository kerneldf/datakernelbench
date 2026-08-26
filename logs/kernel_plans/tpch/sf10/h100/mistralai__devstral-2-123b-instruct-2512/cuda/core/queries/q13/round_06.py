import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q13_kernel(
    const int64_t* __restrict__ c_custkey_ptr,
    const int64_t* __restrict__ o_custkey_filtered_ptr,
    int64_t* __restrict__ c_count_ptr,
    int64_t num_customers,
    int64_t num_filtered_orders
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ int64_t shared_counts[BLOCK_SIZE];

    // Initialize shared memory
    if (threadIdx.x < BLOCK_SIZE) {
        shared_counts[threadIdx.x] = 0;
    }
    __syncthreads();

    if (idx < num_filtered_orders) {
        int64_t o_custkey = o_custkey_filtered_ptr[idx];
        // Parallel reduction for counting matches
        for (int64_t i = 0; i < num_customers; i += gridDim.x * blockDim.x) {
            int64_t current_idx = idx * num_customers + i;
            if (current_idx < num_filtered_orders * num_customers &&
                c_custkey_ptr[i] == o_custkey) {
                atomicAdd((unsigned long long*)(c_count_ptr + i), (unsigned long long)1);
            }
        }
    }
    __syncthreads();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", [](torch::Tensor c_custkey,
                           torch::Tensor o_custkey_filtered,
                           int64_t num_customers) {
        TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64);
        TORCH_CHECK(o_custkey_filtered.scalar_type() == torch::kInt64);
        if (!c_custkey.is_cuda()) c_custkey = c_custkey.cuda();
        if (!o_custkey_filtered.is_cuda()) o_custkey_filtered = o_custkey_filtered.cuda();
        c_custkey = c_custkey.contiguous();
        o_custkey_filtered = o_custkey_filtered.contiguous();

        // Initialize order counts per customer
        auto c_count = torch::zeros_like(c_custkey);

        // Launch kernel to compute counts
        int64_t num_filtered_orders = o_custkey_filtered.numel();
        dim3 blocks((num_filtered_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        q13_kernel<<<blocks, BLOCK_SIZE>>>(
            c_custkey.data_ptr<int64_t>(),
            o_custkey_filtered.data_ptr<int64_t>(),
            c_count.data_ptr<int64_t>(),
            num_customers,
            num_filtered_orders
        );

        // Move to CPU for post-processing
        auto c_count_cpu = c_count.to(torch::kCPU);

        // Unique counts and their frequencies
        auto sorted = c_count_cpu.sort();
        auto sorted_values = sorted.values;
        auto unique = std::get<0>(torch::unique_consecutive(sorted_values, true, true));
        auto counts = torch::bincount(c_count_cpu);

        // Get counts for unique values
        auto unique_counts = unique.to(torch::kInt64);
        std::vector<int64_t> final_counts;
        for (int64_t i = 0; i < unique.numel(); ++i) {
            int64_t val = unique[i].item<int64_t>();
            final_counts.push_back(counts[val].item<int64_t>());
        }

        auto counts_tensor = torch::tensor(final_counts, torch::dtype(torch::kInt64).device(torch::kCPU));
        auto sorted_counts = counts_tensor.argsort(0, true);
        auto sorted_unique = unique.index_select(0, sorted_counts);
        auto sorted_counts_tensor = counts_tensor.index_select(0, sorted_counts);

        return std::make_tuple(sorted_unique.to(torch::kCUDA), sorted_counts_tensor.to(torch::kCUDA));
    }, "TPC-H Q13 CUDA launcher");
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
        name="q13_cuda_ext_v1_v2",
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
    results = _EXT.q13_launcher(c_custkey, o_custkey_filtered, num_customers)
    return results[0], results[1]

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

    # Use max custkey as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
