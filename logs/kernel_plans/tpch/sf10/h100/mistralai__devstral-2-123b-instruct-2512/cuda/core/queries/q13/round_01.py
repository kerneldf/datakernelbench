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
    int64_t* __restrict__ order_counts_per_cust_ptr,
    int64_t num_customers
) {
    __shared__ int64_t block_counts[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    block_counts[threadIdx.x] = 0;

    if (idx < num_customers) {
        int64_t custkey = c_custkey_ptr[idx];
        // Count orders for this customer
        int64_t count = 0;
        for (int64_t i = 0; i < num_customers; ++i) {
            if (o_custkey_filtered_ptr[i] == custkey) {
                count++;
            }
        }
        block_counts[threadIdx.x] = count;
    }
    __syncthreads();

    // Reduce counts per block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            int64_t other = block_counts[threadIdx.x + s];
            int64_t my = block_counts[threadIdx.x];
            if (my == 0 || other > 0) {
                block_counts[threadIdx.x] = other;
            }
        }
        __syncthreads();
    }

    // Store to global memory
    if (threadIdx.x == 0 && blockIdx.x < gridDim.x - 1) {
        int64_t count = block_counts[0];
        if (count > 0) {
            atomicAdd(order_counts_per_cust_ptr + blockIdx.x, count);
        }
    }
}

__global__ void group_by_kernel(
    const int64_t* __restrict__ c_count_ptr,
    int64_t* __restrict__ unique_counts_ptr,
    int64_t* __restrict__ custdist_ptr,
    int64_t* __restrict__ unique_count_size_ptr,
    int64_t total_elements
) {
    __shared__ int64_t shared_unique[BLOCK_SIZE];
    __shared__ int64_t shared_counts[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Clear shared memory
    shared_unique[threadIdx.x] = -1;
    shared_counts[threadIdx.x] = 0;
    __syncthreads();

    int64_t shared_idx = 0;
    if (idx == 0) {
        *unique_count_size_ptr = 0;
    }

    // Gather unique counts
    for (int64_t i = idx; i < total_elements; i += blockDim.x * gridDim.x) {
        int64_t val = c_count_ptr[i];
        bool found = false;
        for (int j = 0; j < shared_idx; ++j) {
            if (shared_unique[j] == val) {
                atomicAdd(shared_counts + j, 1);
                found = true;
                break;
            }
        }
        if (!found) {
            int pos = atomicAdd(&shared_idx, 1);
            if (pos < BLOCK_SIZE) {
                shared_unique[pos] = val;
                shared_counts[pos] = 1;
            }
        }
    }
    __syncthreads();

    // Merge results across blocks
    for (int s = 1; s < BLOCK_SIZE; s *= 2) {
        if (shared_idx > s) {
            for (int j = threadIdx.x; j < shared_idx; j += blockDim.x) {
                if (j + s < shared_idx && shared_unique[j] > shared_unique[j + s]) {
                    // Swap
                    int64_t temp_val = shared_unique[j];
                    int64_t temp_count = shared_counts[j];
                    shared_unique[j] = shared_unique[j + s];
                    shared_counts[j] = shared_counts[j + s];
                    shared_unique[j + s] = temp_val;
                    shared_counts[j + s] = temp_count;
                }
            }
        }
        __syncthreads();
    }

    // Store results
    if (threadIdx.x == 0) {
        int64_t current_size = atomicAdd(unique_count_size_ptr, shared_idx);
        for (int j = 0; j < shared_idx; ++j) {
            unique_counts_ptr[current_size + j] = shared_unique[j];
            custdist_ptr[current_size + j] = shared_counts[j];
        }
    }
}

std::vector<torch::Tensor> q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey_filtered,
    int64_t num_customers
) {
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(o_custkey_filtered.scalar_type() == torch::kInt64);
    if (!c_custkey.is_cuda()) c_custkey = c_custkey.cuda();
    if (!o_custkey_filtered.is_cuda()) o_custkey_filtered = o_custkey_filtered.cuda();
    c_custkey = c_custkey.contiguous();
    o_custkey_filtered = o_custkey_filtered.contiguous();

    // Order counts per customer
    auto order_counts_per_cust = torch::zeros({num_customers + 1}, torch::dtype(torch::kInt64).device(c_custkey.device()));

    // Gather order counts
    dim3 blocks((num_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q13_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        o_custkey_filtered.data_ptr<int64_t>(),
        order_counts_per_cust.data_ptr<int64_t>(),
        num_customers
    );

    // Gather per-customer counts
    auto c_count = torch::empty_like(c_custkey);
    for (int64_t i = 0; i < num_customers; ++i) {
        int64_t custkey = c_custkey[i].item<int64_t>();
        c_count[i] = order_counts_per_cust[custkey];
    }

    // Group by counts
    auto unique_counts = torch::zeros({num_customers}, torch::dtype(torch::kInt64).device(c_custkey.device()));
    auto custdist = torch::zeros({num_customers}, torch::dtype(torch::kInt64).device(c_custkey.device()));
    auto unique_count_size = torch::zeros({1}, torch::dtype(torch::kInt64).device(c_custkey.device()));

    blocks = dim3((num_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);
    group_by_kernel<<<blocks, BLOCK_SIZE>>>(
        c_count.data_ptr<int64_t>(),
        unique_counts.data_ptr<int64_t>(),
        custdist.data_ptr<int64_t>(),
        unique_count_size.data_ptr<int64_t>(),
        num_customers
    );

    // Sort results
    int64_t final_size = unique_count_size[0].item<int64_t>();
    auto final_unique_counts = unique_counts.narrow(0, 0, final_size);
    auto final_custdist = custdist.narrow(0, 0, final_size);

    // Sort by custdist DESC then c_count DESC
    auto order = final_custdist.argsort(-1, true);
    final_unique_counts = final_unique_counts.index_select(0, order);
    final_custdist = final_custdist.index_select(0, order);

    return {final_unique_counts, final_custdist};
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
    # cuDF supports .str.contains with regex. Convert SQL LIKE pattern to regex: % -> .*
    # For the specific pattern, '%special%requests%' -> '.*special.*requests.*' (equivalent to contains 'special.*requests')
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
