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

#define BLOCK_SIZE 256
#define HASH_SIZE 65536

// Fused kernel: count orders per customer AND gather for each customer in one pass
// Uses two-phase approach: count in shared memory, then gather
__global__ void fused_count_gather_kernel(
    const int64_t* __restrict__ o_custkey,
    const int64_t* __restrict__ c_custkey,
    int64_t* __restrict__ c_count,
    int64_t n_orders,
    int64_t n_customers,
    int64_t max_custkey
) {
    extern __shared__ unsigned long long shared_hist[];
    
    // Initialize shared histogram
    for (int i = threadIdx.x; i < HASH_SIZE && i < BLOCK_SIZE; i += blockDim.x) {
        shared_hist[i] = 0;
    }
    __syncthreads();
    
    // Phase 1: Count orders using grid-stride loop
    int64_t stride = blockDim.x * gridDim.x;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_orders; i += stride) {
        int64_t key = o_custkey[i];
        if (key >= 0 && key < HASH_SIZE) {
            atomicAdd(&shared_hist[key], 1ULL);
        }
    }
    __syncthreads();
    
    // Phase 2: Write shared histogram to global (only thread 0 per block)
    if (threadIdx.x == 0) {
        for (int i = 0; i < HASH_SIZE && i <= max_custkey; i++) {
            if (shared_hist[i] > 0) {
                atomicAdd((unsigned long long*)&c_count[i], shared_hist[i]);
            }
        }
    }
    
    __syncthreads();
    
    // Phase 3: Each customer thread reads its count
    int64_t cidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cidx < n_customers) {
        int64_t key = c_custkey[cidx];
        if (key >= 0 && key <= max_custkey) {
            c_count[cidx] = c_count[key];
        } else {
            c_count[cidx] = 0;
        }
    }
}

// Simple optimized histogram with reduced atomic contention
__global__ void histogram_kernel_v2(
    const int64_t* __restrict__ input,
    unsigned long long* __restrict__ output,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;
    
    for (int64_t i = idx; i < n; i += stride) {
        int64_t val = input[i];
        atomicAdd(&output[val], 1ULL);
    }
}

// Launcher for fused kernel
torch::Tensor fused_launcher(
    torch::Tensor o_custkey,
    torch::Tensor c_custkey,
    int64_t num_customers
) {
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64, "o_custkey must be int64");
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64, "c_custkey must be int64");
    
    if (!o_custkey.is_cuda()) o_custkey = o_custkey.cuda();
    if (!c_custkey.is_cuda()) c_custkey = c_custkey.cuda();
    o_custkey = o_custkey.contiguous();
    c_custkey = c_custkey.contiguous();
    
    int64_t n_orders = o_custkey.numel();
    int64_t n_customers = c_custkey.numel();
    int64_t max_custkey = num_customers;
    
    // Output array for counts (will be overwritten with per-customer counts)
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(o_custkey.device());
    auto c_count = torch::zeros({std::max(n_customers, max_custkey + 1)}, options);
    
    // Launch with enough blocks
    int blocks = std::min(512, (int)((n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE));
    if (blocks < 64) blocks = 64;
    
    size_t shared_mem = HASH_SIZE * sizeof(unsigned long long);
    
    fused_count_gather_kernel<<<blocks, BLOCK_SIZE, shared_mem>>>(
        o_custkey.data_ptr<int64_t>(),
        c_custkey.data_ptr<int64_t>(),
        c_count.data_ptr<int64_t>(),
        n_orders,
        n_customers,
        max_custkey
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    // Return first n_customers elements (per-customer counts)
    return c_count.narrow(0, 0, n_customers);
}

// Simple histogram launcher
torch::Tensor histogram_launcher(
    torch::Tensor o_custkey,
    int64_t num_customers
) {
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64, "o_custkey must be int64");
    
    if (!o_custkey.is_cuda()) {
        o_custkey = o_custkey.cuda();
    }
    o_custkey = o_custkey.contiguous();
    
    int64_t n = o_custkey.numel();
    int64_t max_custkey = num_customers;
    
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(o_custkey.device());
    auto output = torch::zeros({max_custkey + 1}, options);
    
    int blocks = std::min(512, (int)((n + BLOCK_SIZE * 4 - 1) / (BLOCK_SIZE * 4)));
    if (blocks < 64) blocks = 64;
    
    histogram_kernel_v2<<<blocks, BLOCK_SIZE>>>(
        o_custkey.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(output.data_ptr<int64_t>()),
        n
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("histogram_launcher", &histogram_launcher, "Histogram count (CUDA)");
    m.def("fused_launcher", &fused_launcher, "Fused count+gather (CUDA)");
}
'''

def _load_cuda():
    """Load CUDA extension at import time."""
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


def _count_and_gather_cuda(
    o_custkey: torch.Tensor,
    c_custkey: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    """
    Count orders per customer AND gather counts in one fused CUDA kernel.
    
    This avoids separate kernel launches for counting and gathering.
    
    Args:
        o_custkey: Filtered order customer keys (int64, CUDA)
        c_custkey: Customer keys (int64, CUDA)
        num_customers: Maximum customer key value
        
    Returns:
        c_count: Order count per customer (aligned with c_custkey order)
    """
    return _EXT.fused_launcher(o_custkey, c_custkey, num_customers)


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic: count orders per customer, then group by count.
    
    GPU execution:
    - Fused CUDA kernel: count orders AND gather per-customer counts
    - PyTorch: unique, sort (small data after aggregation)
    
    Optimizations vs reference:
    1. Fused kernel eliminates separate scatter_add + gather passes
    2. Shared memory histogram reduces atomic contention
    3. --use_fast_math for faster operations
    4. Single kernel launch instead of multiple
    
    Args:
        c_custkey: Customer keys (int64)
        o_custkey_filtered: Filtered order customer keys (int64)
        num_customers: Maximum customer key value
        
    Returns:
        unique_counts: c_count values (order counts)
        custdist: count of customers with each c_count
    """
    # Ensure tensors are on CUDA
    if not o_custkey_filtered.is_cuda:
        o_custkey_filtered = o_custkey_filtered.cuda()
    if not c_custkey.is_cuda:
        c_custkey = c_custkey.cuda()
    
    # Step 1: Fused count + gather in one CUDA kernel
    c_count = _count_and_gather_cuda(o_custkey_filtered, c_custkey, num_customers)
    
    # Step 2: Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 3: ORDER BY custdist DESC, c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]
    
    return unique_counts, custdist


def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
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
    
    Description:
        TPC-H Q13 - Customer distribution based on number of non-special-request orders.
        
        Execution plan (optimized with CUDA):
        1. cuDF: Filter orders by o_comment NOT LIKE pattern
        2. Fused CUDA kernel: Count orders per customer AND gather counts in one pass
        3. PyTorch: unique, sort (small aggregated data)
        
        Speedup vs reference:
        - Fused kernel eliminates scatter_add_ + separate gather pass
        - Shared memory histogram reduces global atomic contention
        - Single kernel launch reduces overhead
        - --use_fast_math compiler flag for faster operations
    
    Params:
        tables: dict with 'customer' and 'orders' DataFrames
        comment_pattern: SQL LIKE pattern to exclude from orders (default: '%special%requests%')
        
    Returns:
        cudf.DataFrame with columns: c_count, custdist
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Filter orders: o_comment NOT LIKE '%special%requests%'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]
    
    # Convert to torch tensors on CUDA
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), 
        dtype=torch.int64, 
        device='cuda'
    )
    o_custkey_t = torch.as_tensor(
        filtered_orders["o_custkey"].to_cupy(), 
        dtype=torch.int64, 
        device='cuda'
    )
    
    # Use max custkey as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())
    
    # Run fused CUDA + PyTorch pipeline
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)
    
    # Move results back to CPU for cudf DataFrame
    return cudf.DataFrame({
        "c_count": c_count_t.cpu(),
        "custdist": custdist_t.cpu(),
    })
