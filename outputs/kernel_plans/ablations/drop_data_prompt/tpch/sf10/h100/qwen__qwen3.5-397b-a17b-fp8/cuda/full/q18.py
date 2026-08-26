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
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

#define BLOCK_SIZE 1024

// Kernel to aggregate quantities by inverse indices (scatter_add equivalent)
// Each thread atomically adds its quantity to the corresponding unique key's sum
__global__ void scatter_add_kernel(
    const int64_t* __restrict__ inverse,
    const double* __restrict__ quantities,
    double* __restrict__ sums,
    int64_t n_elements,
    int64_t n_unique
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t key_idx = inverse[idx];
        if (key_idx >= 0 && key_idx < n_unique) {
            double qty = quantities[idx];
            atomicAdd(&sums[key_idx], qty);
        }
    }
}

// Kernel to filter unique keys by threshold and compact results
// Uses atomic counter to write qualifying keys to output arrays
__global__ void filter_threshold_kernel(
    const int64_t* __restrict__ unique_keys,
    const double* __restrict__ sums,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_sums,
    unsigned long long* __restrict__ out_count,
    int64_t n_unique,
    double threshold
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_unique) {
        if (sums[idx] > threshold) {
            unsigned long long pos = atomicAdd(out_count, 1ULL);
            out_keys[pos] = unique_keys[idx];
            out_sums[pos] = sums[idx];
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> q18_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_quantity,
    double qty_threshold
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64, "l_orderkey must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    
    // Ensure CUDA and contiguous
    if (!l_orderkey.is_cuda()) l_orderkey = l_orderkey.cuda();
    if (!l_quantity.is_cuda()) l_quantity = l_quantity.cuda();
    l_orderkey = l_orderkey.contiguous();
    l_quantity = l_quantity.contiguous();
    
    int64_t n = l_orderkey.numel();
    if (n == 0) {
        return std::make_tuple(
            torch::empty({0}, l_orderkey.options()),
            torch::empty({0}, l_quantity.options()),
            torch::empty({0}, l_orderkey.options())
        );
    }
    
    // Step 1: Sort orderkeys for unique extraction (thrust GPU-accelerated)
    torch::Tensor keys_sorted = l_orderkey.clone();
    thrust::sort(thrust::device, 
                 keys_sorted.data_ptr<int64_t>(),
                 keys_sorted.data_ptr<int64_t>() + n);
    
    // Step 2: Extract unique keys (thrust::unique)
    torch::Tensor keys_unique = keys_sorted.clone();
    auto end = thrust::unique(thrust::device,
                              keys_unique.data_ptr<int64_t>(),
                              keys_unique.data_ptr<int64_t>() + n);
    int64_t n_unique = end - keys_unique.data_ptr<int64_t>();
    
    if (n_unique == 0) {
        return std::make_tuple(
            torch::empty({0}, l_orderkey.options()),
            torch::empty({0}, l_quantity.options()),
            torch::empty({0}, l_orderkey.options())
        );
    }
    
    keys_unique = keys_unique.narrow(0, 0, n_unique).clone();
    
    // Step 3: Create inverse mapping using lower_bound (which unique index each element maps to)
    torch::Tensor inverse = torch::empty({n}, l_orderkey.options());
    thrust::lower_bound(thrust::device,
                        keys_unique.data_ptr<int64_t>(),
                        keys_unique.data_ptr<int64_t>() + n_unique,
                        l_orderkey.data_ptr<int64_t>(),
                        l_orderkey.data_ptr<int64_t>() + n,
                        inverse.data_ptr<int64_t>());
    
    // Step 4: Aggregate quantities by inverse indices (CUDA scatter_add)
    torch::Tensor sums = torch::zeros({n_unique}, l_quantity.options());
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    scatter_add_kernel<<<blocks, BLOCK_SIZE>>>(
        inverse.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        sums.data_ptr<double>(),
        n,
        n_unique
    );
    cudaDeviceSynchronize();
    
    // Step 5: Filter by threshold and compact results (CUDA)
    torch::Tensor out_keys = torch::empty({n_unique}, l_orderkey.options());
    torch::Tensor out_sums = torch::empty({n_unique}, l_quantity.options());
    torch::Tensor out_count = torch::zeros({1}, torch::kInt64);
    
    int filter_blocks = (n_unique + BLOCK_SIZE - 1) / BLOCK_SIZE;
    filter_threshold_kernel<<<filter_blocks, BLOCK_SIZE>>>(
        keys_unique.data_ptr<int64_t>(),
        sums.data_ptr<double>(),
        out_keys.data_ptr<int64_t>(),
        out_sums.data_ptr<double>(),
        (unsigned long long*)out_count.data_ptr(),
        n_unique,
        qty_threshold
    );
    cudaDeviceSynchronize();
    
    int64_t count = out_count.item<int64_t>();
    if (count > 0) {
        out_keys = out_keys.narrow(0, 0, count).clone();
        out_sums = out_sums.narrow(0, 0, count).clone();
    } else {
        out_keys = torch::empty({0}, l_orderkey.options());
        out_sums = torch::empty({0}, l_quantity.options());
    }
    
    // Return: big_keys (filtered), big_sums (filtered), all_unique_keys (for API compatibility)
    return std::make_tuple(out_keys, out_sums, keys_unique);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q18_launcher", &q18_launcher, "TPC-H Q18 lineitem aggregation (CUDA fused scatter_add + filter)");
}
'''

def _load_cuda():
    """
    Compile CUDA extension at import time.
    Writes _CUDA_SOURCE to temp .cu file, compiles with nvcc for H100 (sm_90).
    Returns loaded extension module with q18_launcher function.
    """
    tmpdir = tempfile.mkdtemp(prefix="q18_cuda_")
    cu_path = os.path.join(tmpdir, "_q18_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q18_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )

_EXT = _load_cuda()

def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    CUDA-accelerated aggregation: computes per-order sum of l_quantity,
    then filters orders where sum > threshold.
    
    GPU execution: Uses thrust (GPU) for sort/unique, custom CUDA kernels for
    scatter_add and threshold filter. Fuses operations to reduce memory passes
    compared to separate torch.unique + scatter_add + boolean indexing.
    
    Args:
        l_orderkey: int64 tensor of order keys from lineitem
        l_quantity: float64 tensor of quantities from lineitem
        qty_threshold: filter threshold for HAVING clause
    
    Returns:
        big_keys: orderkeys with sum > threshold
        big_sums: their corresponding sums
        unique_keys: all unique orderkeys (for API compatibility)
    """
    # Ensure tensors are on CUDA and contiguous for kernel launch
    if not l_orderkey.is_cuda:
        l_orderkey = l_orderkey.cuda()
    if not l_quantity.is_cuda:
        l_quantity = l_quantity.cuda()
    
    l_orderkey = l_orderkey.contiguous()
    l_quantity = l_quantity.contiguous()
    
    big_keys, big_sums, unique_keys = _EXT.q18_launcher(
        l_orderkey, l_quantity, float(qty_threshold)
    )
    
    return big_keys, big_sums, unique_keys

def run_query(tables: dict[str, cudf.DataFrame], qty_threshold: float = 300.0, limit: int = 100) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;
    
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
                 Hot path (lineitem groupby aggregation) runs in CUDA with fused scatter_add + filter
                 kernels, reducing memory passes vs separate torch operations. Joins and sorting
                 remain in cuDF for efficient string handling and complex relational operations.
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables "customer", "orders", "lineitem"
        qty_threshold (float): HAVING sum(l_quantity) > threshold (default 300.0)
        limit (int): number of rows to return (default 100)
    
    Returns:
        cudf.DataFrame: Result with columns c_name, c_custkey, o_orderkey, o_orderdate,
                        o_totalprice, sum(l_quantity)
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in CUDA ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
