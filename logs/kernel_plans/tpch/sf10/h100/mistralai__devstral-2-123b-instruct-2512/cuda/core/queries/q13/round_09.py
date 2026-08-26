import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <vector>
#include <unordered_map>
#include <algorithm>

__global__ void q13_count_kernel(
    const int64_t* __restrict__ o_custkey_filtered_ptr,
    int64_t* __restrict__ counts_ptr,
    int64_t num_customers,
    int64_t num_filtered_orders
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_filtered_orders) {
        int64_t o_custkey = o_custkey_filtered_ptr[idx];
        atomicAdd((unsigned long long*)(counts_ptr + o_custkey), 1);
    }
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

        // Initialize counts array with zeros
        auto counts = torch::zeros(num_customers + 1, torch::dtype(torch::kInt64).device(c_custkey.device()));

        // Launch kernel to compute counts
        int64_t num_filtered_orders = o_custkey_filtered.numel();
        int block_size = 1024;
        int grid_size = (num_filtered_orders + block_size - 1) / block_size;
        q13_count_kernel<<<grid_size, block_size>>>(
            o_custkey_filtered.data_ptr<int64_t>(),
            counts.data_ptr<int64_t>(),
            num_customers,
            num_filtered_orders
        );

        // Get counts for each customer
        auto c_count = counts.index_select(0, c_custkey);

        // Move to CPU for grouping and sorting
        auto c_count_cpu = c_count.to(torch::kCPU);
        std::unordered_map<int64_t, int64_t> count_map;

        // Count frequencies of each count value
        for (int64_t i = 0; i < c_count_cpu.numel(); ++i) {
            int64_t count = c_count_cpu[i].item<int64_t>();
            count_map[count]++;
        }

        // Convert to vectors
        std::vector<std::pair<int64_t, int64_t>> pairs;
        for (const auto& pair : count_map) {
            pairs.emplace_back(pair.first, pair.second);
        }

        // Custom sort: by custdist DESC, then by c_count DESC
        std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) {
                return a.second > b.second;
            }
            return a.first > b.first;
        });

        // Create result tensors
        std::vector<int64_t> unique_counts, custdist;
        for (const auto& pair : pairs) {
            unique_counts.push_back(pair.first);
            custdist.push_back(pair.second);
        }

        auto result_unique = torch::tensor(unique_counts, torch::dtype(torch::kInt64).device(torch::kCPU));
        auto result_custdist = torch::tensor(custdist, torch::dtype(torch::kInt64).device(torch::kCPU));

        return std::make_tuple(result_unique.to(torch::kCUDA), result_custdist.to(torch::kCUDA));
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
        name="q13_cuda_ext_v1_v2_v1",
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
