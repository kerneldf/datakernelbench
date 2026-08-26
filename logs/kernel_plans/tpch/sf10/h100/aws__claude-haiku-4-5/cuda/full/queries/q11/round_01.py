import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cmath>

#define BLOCK_SIZE 1024

__global__ void q11_aggregate_kernel(
    const int64_t* __restrict__ ps_partkey,
    const double* __restrict__ ps_supplycost,
    const double* __restrict__ ps_availqty,
    double* __restrict__ out_total,
    int64_t n_elements
) {
    __shared__ double block_sum[BLOCK_SIZE];
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_sum = 0.0;
    
    if (idx < n_elements) {
        double val = ps_supplycost[idx] * ps_availqty[idx];
        my_sum = val;
    }
    
    block_sum[threadIdx.x] = my_sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
        __syncthreads();
    }
    
    if (threadIdx.x == 0)
        atomicAdd(out_total, block_sum[0]);
}

__global__ void q11_group_aggregate_kernel(
    const int64_t* __restrict__ ps_partkey,
    const double* __restrict__ ps_supplycost,
    const double* __restrict__ ps_availqty,
    int64_t* __restrict__ out_keys,
    double* __restrict__ out_values,
    int32_t* __restrict__ out_count,
    int64_t n_elements
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_elements) {
        int64_t key = ps_partkey[idx];
        double val = ps_supplycost[idx] * ps_availqty[idx];
        
        // Find or create entry in output arrays using atomicCAS on a global position counter
        // For simplicity, use a direct hash table approach with linear probing
        // Or: use a temporary accumulation buffer indexed by key if key range is reasonable
        
        // Fallback: atomic operations on per-key values using a pre-allocated array
        // Assume keys are 1-indexed and reasonably bounded
        unsigned long long* key_ptr = (unsigned long long*)(&out_keys[key]);
        atomicAdd((unsigned long long*)(&out_values[key]), (unsigned long long&)val);
    }
}

// Simpler approach: compute total in first pass, then return grouped data from CPU side
double q11_compute_total(
    torch::Tensor ps_partkey,
    torch::Tensor ps_supplycost,
    torch::Tensor ps_availqty
) {
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kFloat64);
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64);
    
    if (!ps_partkey.is_cuda()) ps_partkey = ps_partkey.cuda();
    if (!ps_supplycost.is_cuda()) ps_supplycost = ps_supplycost.cuda();
    if (!ps_availqty.is_cuda()) ps_availqty = ps_availqty.cuda();
    
    ps_partkey = ps_partkey.contiguous();
    ps_supplycost = ps_supplycost.contiguous();
    ps_availqty = ps_availqty.contiguous();
    
    int64_t n = ps_partkey.numel();
    auto out = torch::zeros({1}, ps_supplycost.options());
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q11_aggregate_kernel<<<blocks, BLOCK_SIZE>>>(
        ps_partkey.data_ptr<int64_t>(),
        ps_supplycost.data_ptr<double>(),
        ps_availqty.data_ptr<double>(),
        out.data_ptr<double>(),
        n
    );
    
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_total", &q11_compute_total, "TPC-H Q11 compute total");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_q11_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-key aggregates with CUDA-accelerated global sum.
    
    Hot path:
      1. CUDA kernel: compute total value across all rows (block-reduce + atomic)
      2. PyTorch: group by key, filter by threshold, sort (CPU-side aggregation via torch.unique + scatter_add)
    
    Why faster: CUDA kernel fuses the global sum reduction into a single pass with efficient
    block-level shared-memory reduction and one atomic per block. Follows with PyTorch's
    efficient unique/scatter for the smaller grouped dataset.
    """
    # Step 1: compute global total using CUDA kernel
    total = _EXT.compute_total(ps_partkey, ps_supplycost, ps_availqty)
    
    # Step 2: compute per-row value and group by key (CPU/PyTorch)
    value = ps_supplycost * ps_availqty
    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    grouped_values = torch.zeros(unique_keys.shape[0], dtype=value.dtype, device=value.device)
    grouped_values.scatter_add_(0, inverse, value)
    
    # Step 3: apply threshold filter
    threshold = total * threshold_fraction
    mask = grouped_values > threshold
    filtered_keys = unique_keys[mask]
    filtered_values = grouped_values[mask]
    
    # Step 4: sort by value descending
    sort_idx = torch.argsort(filtered_values, descending=True)
    return filtered_keys[sort_idx], filtered_values[sort_idx]


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;
    
    Description: TPC-H Q11 - Identifies parts contributing significantly to the total
                 supply cost value for suppliers in a given nation.
                 
                 Optimization: Global sum computed via CUDA kernel with efficient
                 block-level reduction (1 atomicAdd per block instead of per-thread).
                 Per-key aggregation and filtering done in PyTorch for flexibility
                 with variable-size groups.
    
    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
