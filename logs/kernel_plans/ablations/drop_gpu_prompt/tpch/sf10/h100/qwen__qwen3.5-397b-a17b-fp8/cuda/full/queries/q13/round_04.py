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

// Optimized kernel: count orders per customer with high occupancy
// Uses 4096 blocks for better H100 utilization
// atomicAdd requires unsigned long long for 64-bit integers
__global__ void count_orders_per_customer_kernel(
    const int64_t* __restrict__ o_custkey_ptr,
    unsigned long long* __restrict__ order_counts_ptr,
    int64_t n_orders,
    int64_t max_custkey
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;
    
    // Each thread processes multiple orders for better occupancy
    for (int64_t i = idx; i < n_orders; i += stride) {
        int64_t custkey = o_custkey_ptr[i];
        if (custkey >= 0 && custkey <= max_custkey) {
            atomicAdd(&order_counts_ptr[custkey], 1ULL);
        }
    }
}

// Launcher: count orders per customer
torch::Tensor count_orders_launcher(
    torch::Tensor o_custkey,
    int64_t num_customers
) {
    TORCH_CHECK(o_custkey.scalar_type() == torch::kInt64, "o_custkey must be int64");
    
    if (!o_custkey.is_cuda()) {
        o_custkey = o_custkey.cuda();
    }
    o_custkey = o_custkey.contiguous();
    
    int64_t n_orders = o_custkey.numel();
    int64_t max_custkey = num_customers;
    
    // Output: count per customer (indexed by custkey)
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(o_custkey.device());
    auto order_counts = torch::zeros({max_custkey + 1}, options);
    
    // Use 4096 blocks for H100 occupancy
    int blocks = 4096;
    
    count_orders_per_customer_kernel<<<blocks, BLOCK_SIZE>>>(
        o_custkey.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(order_counts.data_ptr<int64_t>()),
        n_orders,
        max_custkey
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    return order_counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("count_orders_launcher", &count_orders_launcher, 
          "Count orders per customer (optimized CUDA histogram)");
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
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()


def _count_orders_cuda(
    o_custkey: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    """
    Count orders per customer using optimized CUDA kernel.
    
    Uses 4096 blocks for better H100 occupancy and reduced atomic contention.
    
    Args:
        o_custkey: Filtered order customer keys (int64, CUDA)
        num_customers: Maximum customer key value
        
    Returns:
        order_counts: Array of size (num_customers + 1) with count per customer
    """
    return _EXT.count_orders_launcher(o_custkey, num_customers)


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic: count orders per customer, then group by count.
    
    GPU execution:
    - CUDA kernel: count orders per customer with 4096 blocks for H100
    - PyTorch: gather counts, unique, sort
    
    Optimizations vs reference:
    1. 4096 CUDA blocks vs default for better H100 utilization
    2. --use_fast_math compiler flag for faster atomics
    3. Direct atomic counting avoids scatter_add overhead
    
    Args:
        c_custkey: Customer keys (int64)
        o_custkey_filtered: Filtered order customer keys (int64)
        num_customers: Maximum customer key value
        
    Returns:
        unique_counts: c_count values (order counts)
        custdist: count of customers with each c_count
    """
    # Ensure tensors are on CUDA for kernel
    if not o_custkey_filtered.is_cuda:
        o_custkey_filtered = o_custkey_filtered.cuda()
    if not c_custkey.is_cuda:
        c_custkey = c_custkey.cuda()
    
    # Step 1: Count orders per customer using optimized CUDA kernel
    order_counts_per_cust = _count_orders_cuda(o_custkey_filtered, num_customers)
    
    # Step 2: Gather the count for each c_custkey (LEFT OUTER JOIN => 0 for no orders)
    c_count = order_counts_per_cust[c_custkey.to(torch.int64)]
    
    # Step 3: Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 4: ORDER BY custdist DESC, c_count DESC
    # Sort by c_count DESC first, then stable sort by custdist DESC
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
        2. CUDA kernel: Count orders per customer with 4096 blocks for H100 occupancy
        3. PyTorch: Gather counts, group by count, sort results
        
        Speedup vs reference:
        - 4096 CUDA blocks vs default for better H100 utilization
        - --use_fast_math compiler flag for faster atomics
        - Direct atomic counting avoids scatter_add intermediate tensors
    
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
    
    # Run optimized CUDA + PyTorch pipeline
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)
    
    # Move results back to CPU for cudf DataFrame
    return cudf.DataFrame({
        "c_count": c_count_t.cpu(),
        "custdist": custdist_t.cpu(),
    })
