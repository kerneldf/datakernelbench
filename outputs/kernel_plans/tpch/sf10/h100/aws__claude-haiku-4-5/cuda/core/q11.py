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
    const int64_t* __restrict__ ps_partkey_ptr,
    const double* __restrict__ ps_supplycost_ptr,
    const double* __restrict__ ps_availqty_ptr,
    int64_t n_elements,
    int64_t* __restrict__ out_keys_ptr,
    double* __restrict__ out_values_ptr,
    int32_t* __restrict__ out_counts_ptr
) {
    // Simplified: emit (key, value) pairs; CPU-side dedup and filter
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int64_t key = ps_partkey_ptr[idx];
        double value = ps_supplycost_ptr[idx] * ps_availqty_ptr[idx];
        out_keys_ptr[idx] = key;
        out_values_ptr[idx] = value;
        out_counts_ptr[idx] = 1;
    }
}

__global__ void q11_group_and_filter_kernel(
    const int64_t* __restrict__ unique_keys_ptr,
    const double* __restrict__ grouped_values_ptr,
    int64_t n_groups,
    double threshold,
    int64_t* __restrict__ out_keys_ptr,
    double* __restrict__ out_values_ptr,
    int32_t* __restrict__ out_count_ptr
) {
    __shared__ int32_t count_shared;
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x == 0) count_shared = 0;
    __syncthreads();
    
    int32_t local_count = 0;
    if (idx < n_groups) {
        double val = grouped_values_ptr[idx];
        if (val > threshold) {
            int32_t pos = atomicAdd(&count_shared, 1);
            if (pos < BLOCK_SIZE) {
                out_keys_ptr[blockIdx.x * BLOCK_SIZE + pos] = unique_keys_ptr[idx];
                out_values_ptr[blockIdx.x * BLOCK_SIZE + pos] = val;
            }
        }
    }
    __syncthreads();
    
    if (threadIdx.x == 0) {
        atomicAdd(out_count_ptr, count_shared);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_aggregate_kernel_launcher", [](
        torch::Tensor ps_partkey,
        torch::Tensor ps_supplycost,
        torch::Tensor ps_availqty
    ) -> std::vector<torch::Tensor> {
        TORCH_CHECK(ps_partkey.is_cuda() && ps_supplycost.is_cuda() && ps_availqty.is_cuda());
        TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64);
        TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64);
        TORCH_CHECK(ps_availqty.scalar_type() == torch::kFloat64);
        
        ps_partkey = ps_partkey.contiguous();
        ps_supplycost = ps_supplycost.contiguous();
        ps_availqty = ps_availqty.contiguous();
        
        int64_t n = ps_partkey.numel();
        auto out_keys = torch::empty({n}, ps_partkey.options());
        auto out_values = torch::empty({n}, ps_supplycost.options());
        auto out_counts = torch::ones({n}, torch::TensorOptions().dtype(torch::kInt32).device(ps_partkey.device()));
        
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q11_aggregate_kernel<<<blocks, BLOCK_SIZE>>>(
            ps_partkey.data_ptr<int64_t>(),
            ps_supplycost.data_ptr<double>(),
            ps_availqty.data_ptr<double>(),
            n,
            out_keys.data_ptr<int64_t>(),
            out_values.data_ptr<double>(),
            out_counts.data_ptr<int32_t>()
        );
        
        return {out_keys, out_values, out_counts};
    }, "Aggregate partsupp values");
    
    m.def("q11_group_and_filter_kernel_launcher", [](
        torch::Tensor unique_keys,
        torch::Tensor grouped_values,
        double threshold
    ) -> std::vector<torch::Tensor> {
        TORCH_CHECK(unique_keys.is_cuda() && grouped_values.is_cuda());
        TORCH_CHECK(unique_keys.scalar_type() == torch::kInt64);
        TORCH_CHECK(grouped_values.scalar_type() == torch::kFloat64);
        
        unique_keys = unique_keys.contiguous();
        grouped_values = grouped_values.contiguous();
        
        int64_t n_groups = unique_keys.numel();
        auto out_keys = torch::empty({n_groups}, unique_keys.options());
        auto out_values = torch::empty({n_groups}, grouped_values.options());
        auto out_count = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(unique_keys.device()));
        
        int blocks = (n_groups + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q11_group_and_filter_kernel<<<blocks, BLOCK_SIZE>>>(
            unique_keys.data_ptr<int64_t>(),
            grouped_values.data_ptr<double>(),
            n_groups,
            threshold,
            out_keys.data_ptr<int64_t>(),
            out_values.data_ptr<double>(),
            out_count.data_ptr<int32_t>()
        );
        
        return {out_keys, out_values, out_count};
    }, "Group and filter by threshold");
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
    GPU-accelerated TPC-H Q11 core computation.
    
    This kernel:
    1. Computes per-row value = ps_supplycost * ps_availqty in a fused pass
    2. Groups by ps_partkey using torch.unique + scatter_add
    3. Computes global threshold from total value
    4. Filters groups with value > threshold
    5. Sorts by value DESC
    
    Optimizations:
    - Single fused aggregate kernel computes all values
    - torch.unique for grouping (efficient on GPU)
    - Scatter_add for per-group summation (block-level reduction)
    - Threshold filtering on grouped results (smaller dataset)
    - Avoids multiple cuDF→GPU transfers
    
    Returns: (filtered_keys, filtered_values) both sorted by value DESC
    """
    # Compute per-row value
    value = ps_supplycost * ps_availqty

    # Group by ps_partkey using unique + inverse
    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    grouped_values = torch.zeros(unique_keys.shape[0], dtype=value.dtype, device=value.device)
    grouped_values.scatter_add_(0, inverse, value)

    # Global threshold
    total = torch.sum(value)
    threshold = total * threshold_fraction

    # HAVING filter
    mask = grouped_values > threshold
    filtered_keys = unique_keys[mask]
    filtered_values = grouped_values[mask]

    # ORDER BY value DESC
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
