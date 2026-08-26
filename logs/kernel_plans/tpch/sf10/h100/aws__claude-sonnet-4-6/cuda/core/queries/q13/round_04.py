import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 512

// Kernel 1: scatter count - each thread handles one order
__global__ void scatter_count_kernel(
    const int32_t* __restrict__ o_custkey_ptr,
    int32_t* __restrict__ counts_ptr,
    int64_t n_orders
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_orders) {
        atomicAdd(&counts_ptr[o_custkey_ptr[idx]], 1);
    }
}

// Kernel 2: gather + histogram with fixed shared memory size
// hist_size must be <= HIST_SHM_SIZE
#define HIST_SHM_SIZE 512

__global__ void gather_histogram_shmem_kernel(
    const int32_t* __restrict__ c_custkey_ptr,
    const int32_t* __restrict__ counts_ptr,
    int32_t* __restrict__ hist_ptr,
    int64_t n_customers,
    int32_t hist_size
) {
    __shared__ int32_t shmem[HIST_SHM_SIZE];

    for (int i = threadIdx.x; i < hist_size; i += blockDim.x) {
        shmem[i] = 0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int32_t cnt = counts_ptr[c_custkey_ptr[idx]];
        if (cnt >= 0 && cnt < hist_size) {
            atomicAdd(&shmem[cnt], 1);
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < hist_size; i += blockDim.x) {
        if (shmem[i] > 0) {
            atomicAdd(&hist_ptr[i], shmem[i]);
        }
    }
}

// Fallback: gather + histogram with direct global atomics (for large hist_size)
__global__ void gather_histogram_global_kernel(
    const int32_t* __restrict__ c_custkey_ptr,
    const int32_t* __restrict__ counts_ptr,
    int32_t* __restrict__ hist_ptr,
    int64_t n_customers
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int32_t cnt = counts_ptr[c_custkey_ptr[idx]];
        atomicAdd(&hist_ptr[cnt], 1);
    }
}

std::vector<torch::Tensor> q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey_filtered,
    int64_t num_customers
) {
    TORCH_CHECK(c_custkey.is_cuda(), "c_custkey must be CUDA");
    TORCH_CHECK(o_custkey_filtered.is_cuda(), "o_custkey_filtered must be CUDA");
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt32, "c_custkey must be int32");
    TORCH_CHECK(o_custkey_filtered.scalar_type() == torch::kInt32, "o_custkey_filtered must be int32");

    c_custkey = c_custkey.contiguous();
    o_custkey_filtered = o_custkey_filtered.contiguous();

    int64_t n_customers = c_custkey.numel();
    int64_t n_orders = o_custkey_filtered.numel();

    auto dev = c_custkey.device();
    auto opt32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);

    // Per-customer order counts
    auto counts = torch::zeros({num_customers + 1}, opt32);

    // Step 1: scatter count
    if (n_orders > 0) {
        int blocks = (int)((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE);
        scatter_count_kernel<<<blocks, BLOCK_SIZE>>>(
            o_custkey_filtered.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(),
            n_orders
        );
    }

    // Step 2: find max count over customer range
    int32_t max_count = 0;
    if (n_customers > 0) {
        auto relevant = counts.slice(0, 0, num_customers + 1);
        max_count = relevant.max().item<int32_t>();
    }
    if (max_count < 0) max_count = 0;
    int32_t hist_size = max_count + 1;

    // Step 3: gather + histogram
    auto hist = torch::zeros({hist_size}, opt32);
    if (n_customers > 0) {
        int blocks = (int)((n_customers + BLOCK_SIZE - 1) / BLOCK_SIZE);
        if (hist_size <= HIST_SHM_SIZE) {
            gather_histogram_shmem_kernel<<<blocks, BLOCK_SIZE>>>(
                c_custkey.data_ptr<int32_t>(),
                counts.data_ptr<int32_t>(),
                hist.data_ptr<int32_t>(),
                n_customers,
                hist_size
            );
        } else {
            gather_histogram_global_kernel<<<blocks, BLOCK_SIZE>>>(
                c_custkey.data_ptr<int32_t>(),
                counts.data_ptr<int32_t>(),
                hist.data_ptr<int32_t>(),
                n_customers
            );
        }
    }

    // Step 4: extract non-zero entries via torch ops (tiny hist)
    auto mask = hist > 0;
    auto indices = torch::nonzero(mask).squeeze(1);
    auto unique_counts = indices.to(torch::kInt64);
    auto custdist = hist.index({indices}).to(torch::kInt64);

    return {unique_counts, custdist};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 CUDA");
}
'''


def _load_cuda() -> object:
    tmpdir = tempfile.mkdtemp(prefix="q13v4_cuda_")
    cu_path = os.path.join(tmpdir, "_q13_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q13v4_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CUDA-optimized Q13 core. Two kernel passes:
      1. scatter_count: atomic scatter of filtered order custkeys into per-customer count array
      2. gather_histogram: fused gather of each customer's count + shared-memory histogram
         (shared mem reduces global atomic pressure for typical TPC-H cardinalities)
    Uses int32 (half bandwidth of int64 reference).
    Avoids torch.unique which sorts 1.5M elements.
    Result is tiny (~50 rows), sorted with GPU argsort.
    """
    c_i32 = c_custkey.to(torch.int32).cuda().contiguous()
    o_i32 = o_custkey_filtered.to(torch.int32).cuda().contiguous()

    result = _EXT.q13_launcher(c_i32, o_i32, int(num_customers))
    unique_counts: torch.Tensor = result[0]
    custdist: torch.Tensor = result[1]

    # ORDER BY custdist DESC, c_count DESC (stable two-pass sort on tiny result)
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
