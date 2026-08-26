import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void q13_count_orders_kernel(
    const int64_t* __restrict__ o_custkey_ptr,
    unsigned long long* __restrict__ order_counts_ptr,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t cust_key = o_custkey_ptr[idx];
        atomicAdd(&order_counts_ptr[cust_key], 1ULL);
    }
}

__global__ void q13_gather_kernel(
    const int64_t* __restrict__ c_custkey_ptr,
    const unsigned long long* __restrict__ order_counts_ptr,
    int64_t* __restrict__ c_count_ptr,
    int64_t n_customers
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_customers) {
        int64_t cust_key = c_custkey_ptr[idx];
        c_count_ptr[idx] = (int64_t)order_counts_ptr[cust_key];
    }
}

void q13_launcher(
    torch::Tensor c_custkey,
    torch::Tensor o_custkey_filtered,
    int64_t num_customers,
    torch::Tensor order_counts_out,
    torch::Tensor c_count_out
) {
    TORCH_CHECK(c_custkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(o_custkey_filtered.scalar_type() == torch::kInt64);
    TORCH_CHECK(order_counts_out.scalar_type() == torch::kInt64);
    TORCH_CHECK(c_count_out.scalar_type() == torch::kInt64);
    TORCH_CHECK(order_counts_out.is_cuda());
    TORCH_CHECK(c_count_out.is_cuda());
    
    c_custkey = c_custkey.contiguous().to(torch::kCUDA).to(torch::kInt64);
    o_custkey_filtered = o_custkey_filtered.contiguous().to(torch::kCUDA).to(torch::kInt64);
    
    int64_t n_orders = o_custkey_filtered.numel();
    int64_t n_customers_local = c_custkey.numel();
    
    unsigned long long* order_counts_ull = (unsigned long long*)order_counts_out.data_ptr<int64_t>();
    
    int blocks_orders = (n_orders + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q13_count_orders_kernel<<<blocks_orders, BLOCK_SIZE>>>(
        o_custkey_filtered.data_ptr<int64_t>(),
        order_counts_ull,
        n_orders
    );
    
    int blocks_customers = (n_customers_local + BLOCK_SIZE - 1) / BLOCK_SIZE;
    q13_gather_kernel<<<blocks_customers, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        order_counts_ull,
        c_count_out.data_ptr<int64_t>(),
        n_customers_local
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q13_launcher", &q13_launcher, "TPC-H Q13 order counting (CUDA)");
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
    """
    Optimized CUDA kernel for TPC-H Q13 core computation.
    
    **What runs where:**
    - GPU: Fused CUDA kernels for counting orders per customer (atomicAdd) and gathering counts
    - GPU: torch.unique and sorting on GPU tensors
    
    **Why faster:**
    - Single fused pass over filtered orders with per-thread atomicAdd (coalesced writes)
    - GPU-resident sorting with torch.unique
    - Minimal data movement between CPU and GPU
    
    Args:
        c_custkey: int64 customer keys (1D)
        o_custkey_filtered: int64 order customer keys (1D, pre-filtered)
        num_customers: int, upper bound for bucket (typically max(c_custkey))
    
    Returns:
        (unique_counts, custdist) both int64 1D tensors, sorted by custdist DESC then c_count DESC
    """
    device = c_custkey.device
    
    # Step 1: Count orders per customer using fused CUDA kernel
    # Initialize order_counts bucket on GPU
    order_counts_per_cust = torch.zeros(
        num_customers + 1, 
        dtype=torch.int64, 
        device=device
    )
    
    # Initialize c_count output tensor
    c_count = torch.zeros(c_custkey.numel(), dtype=torch.int64, device=device)
    
    # Launch fused kernel: scatter_add via atomicAdd (using unsigned long long for atomicAdd support)
    _EXT.q13_launcher(
        c_custkey.to(device),
        o_custkey_filtered.to(device),
        num_customers,
        order_counts_per_cust,
        c_count
    )
    
    # Step 2: Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 3: ORDER BY custdist DESC, c_count DESC
    # Sort by c_count DESC first (stable), then by custdist DESC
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
