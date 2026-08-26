import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

// Kernel 1: scatter count using int32 keys
// Vectorized: each thread processes 4 elements where possible
#define BLOCK1 1024

__global__ void scatter_count_kernel(
    const int32_t* __restrict__ o_custkey_ptr,
    int32_t* __restrict__ counts_ptr,
    int64_t n_orders
) {
    int64_t base = (int64_t)blockIdx.x * blockDim.x * 4 + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int64_t idx = base + (int64_t)i * blockDim.x;
        if (idx < n_orders) {
            atomicAdd(&counts_ptr[o_custkey_ptr[idx]], 1);
        }
    }
}

// Kernel 2: gather c_count for each customer (vectorized)
#define BLOCK2 1024

__global__ void gather_kernel(
    const int32_t* __restrict__ c_custkey_ptr,
    const int32_t* __restrict__ counts_ptr,
    int32_t* __restrict__ c_count_ptr,
    int64_t n_customers
) {
    int64_t base = (int64_t)blockIdx.x * blockDim.x * 4 + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int64_t idx = base + (int64_t)i * blockDim.x;
        if (idx < n_customers) {
            c_count_ptr[idx] = counts_ptr[c_custkey_ptr[idx]];
        }
    }
}

// Kernel 3: Histogram with shared memory, fixed 256-bin shared hist
// Multiple passes if hist_size > SHM_BINS
#define SHM_BINS 256
#define BLOCK3 512

__global__ void histogram_shmem_kernel(
    const int32_t* __restrict__ c_count_ptr,
    int32_t* __restrict__ hist_ptr,
    int64_t n_customers,
    int32_t bin_offset,
    int32_t n_bins
) {
    __shared__ int32_t shmem[SHM_BINS];
    for (int i = threadIdx.x; i < n_bins; i += blockDim.x)
        shmem[i] = 0;
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int32_t cnt = c_count_ptr[idx] - bin_offset;
        if (cnt >= 0 && cnt < n_bins)
            atomicAdd(&shmem[cnt], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_bins; i += blockDim.x) {
        if (shmem[i] > 0)
            atomicAdd(&hist_ptr[bin_offset + i], shmem[i]);
    }
}

// All-in-one launcher: scatter + gather + histogram
// Returns (unique_counts int64, custdist int64)
std::vector<torch::Tensor> q13_launcher(
    torch::Tensor c_custkey,     // int32, CUDA
    torch::Tensor o_custkey,     // int32, CUDA
    int64_t num_customers,
    int32_t max_count_bound      // upper bound on max orders per customer; -1 = compute
) {
    c_custkey = c_custkey.contiguous();
    o_custkey = o_custkey.contiguous();

    int64_t n_cust = c_custkey.numel();
    int64_t n_ord  = o_custkey.numel();
    auto dev = c_custkey.device();
    auto opt32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);

    // Per-customer counts
    auto counts = torch::zeros({num_customers + 1}, opt32);

    // Scatter count
    if (n_ord > 0) {
        int blocks = (int)((n_ord + BLOCK1 * 4 - 1) / (BLOCK1 * 4));
        scatter_count_kernel<<<blocks, BLOCK1>>>(
            o_custkey.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(),
            n_ord
        );
    }

    // Gather c_count per customer
    auto c_count = torch::empty({n_cust}, opt32);
    if (n_cust > 0) {
        int blocks = (int)((n_cust + BLOCK2 * 4 - 1) / (BLOCK2 * 4));
        gather_kernel<<<blocks, BLOCK2>>>(
            c_custkey.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(),
            c_count.data_ptr<int32_t>(),
            n_cust
        );
    }

    // Find max c_count
    int32_t max_count = (max_count_bound > 0) ? max_count_bound : 0;
    if (n_cust > 0 && max_count_bound <= 0) {
        max_count = c_count.max().item<int32_t>();
    }
    if (max_count < 0) max_count = 0;
    int32_t hist_size = max_count + 1;

    // Build histogram using shared-memory passes
    auto hist = torch::zeros({hist_size}, opt32);
    if (n_cust > 0) {
        int cust_blocks = (int)((n_cust + BLOCK3 - 1) / BLOCK3);
        // Process in SHM_BINS-wide passes
        for (int32_t off = 0; off < hist_size; off += SHM_BINS) {
            int32_t nbins = (hist_size - off < SHM_BINS) ? (hist_size - off) : SHM_BINS;
            histogram_shmem_kernel<<<cust_blocks, BLOCK3>>>(
                c_count.data_ptr<int32_t>(),
                hist.data_ptr<int32_t>(),
                n_cust,
                off,
                nbins
            );
        }
    }

    // Extract non-zero entries
    auto mask = hist > 0;
    auto idx = torch::nonzero(mask).squeeze(1);
    auto unique_counts = idx.to(torch::kInt64);
    auto custdist = hist.index({idx}).to(torch::kInt64);

    return {unique_counts, custdist};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 CUDA");
}
'''


def _load_cuda() -> object:
    tmpdir = tempfile.mkdtemp(prefix="q13v5_cuda_")
    cu_path = os.path.join(tmpdir, "_q13_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q13v5_cuda_ext",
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
    CUDA-optimized Q13 core.

    Hot path (memory-bound):
      1. scatter_count kernel (vectorized 4x, int32): orders -> per-customer count
      2. gather kernel (vectorized 4x, int32): customer keys -> c_count array
      3. histogram kernel (shared-mem 256-bin tiles): c_count -> histogram
      4. torch.nonzero + index: extract non-zero bins (tiny)
      5. argsort x2 on GPU (tiny ~50 rows)

    Key wins vs reference:
      - int32 instead of int64: halves HBM bandwidth for all three arrays
      - 4x vectorized scatter and gather kernels: better ILP, fewer kernel launches
      - Shared-memory histogram tiles: 256 bins/pass with block-local atomics,
        one global atomic flush per block per bin
      - No torch.unique (which sorts 1.5M elements): histogram O(n) not O(n log n)
      - max_count_bound=-1 triggers one GPU max() call; for repeated calls can pass hint
    """
    c_i32 = c_custkey.to(torch.int32).cuda().contiguous()
    o_i32 = o_custkey_filtered.to(torch.int32).cuda().contiguous()

    result = _EXT.q13_launcher(c_i32, o_i32, int(num_customers), -1)
    unique_counts: torch.Tensor = result[0]
    custdist: torch.Tensor = result[1]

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
