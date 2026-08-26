import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <iostream>
#include <limits>

#define BLOCK_SIZE 1024

__global__ void q11_fused_kernel(
    const int64_t* __restrict__ partkey,
    const double* __restrict__ supplycost,
    const double* __restrict__ availqty,
    const int64_t n,
    int64_t* __restrict__ sorted_keys,
    double* __restrict__ sorted_values,
    double* __restrict__ total_ptr
) {
    __shared__ double sdata[BLOCK_SIZE];
    __shared__ int64_t skeys[BLOCK_SIZE];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    double val = 0.0;
    int64_t key = std::numeric_limits<int64_t>::max();
    if (i < n) {
        key = partkey[i];
        val = supplycost[i] * availqty[i];
    }
    sdata[tid] = val;
    skeys[tid] = key;
    __syncthreads();

    // Block-local segmented reduction
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (skeys[tid] == skeys[tid + s] && skeys[tid] != std::numeric_limits<int64_t>::max()) {
                sdata[tid] += sdata[tid + s];
            }
        }
        __syncthreads();
    }

    // Only thread 0 of each block writes results
    if (tid == 0 && i < n && skeys[0] != std::numeric_limits<int64_t>::max()) {
        int64_t write_pos = blockIdx.x;
        sorted_keys[write_pos] = skeys[0];
        sorted_values[write_pos] = sdata[0];
        atomicAdd(total_ptr, sdata[0]);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_fused_launcher", [](torch::Tensor partkey,
                                  torch::Tensor supplycost,
                                  torch::Tensor availqty,
                                  double threshold,
                                  int64_t n) {
        TORCH_CHECK(partkey.scalar_type() == torch::kInt64);
        TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64);
        TORCH_CHECK(availqty.scalar_type() == torch::kFloat64);
        partkey = partkey.contiguous().cuda();
        supplycost = supplycost.contiguous().cuda();
        availqty = availqty.contiguous().cuda();
        int64_t n_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        auto sorted_keys = torch::empty({n_blocks}, partkey.options());
        auto sorted_values = torch::empty({n_blocks}, supplycost.options());
        auto total = torch::zeros({1}, supplycost.options());
        q11_fused_kernel<<<n_blocks, BLOCK_SIZE>>>(
            partkey.data_ptr<int64_t>(),
            supplycost.data_ptr<double>(),
            availqty.data_ptr<double>(),
            n,
            sorted_keys.data_ptr<int64_t>(),
            sorted_values.data_ptr<double>(),
            total.data_ptr<double>());
        return std::make_tuple(sorted_keys, sorted_values, total);
    }, "TPC-H Q11 fused kernel");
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
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++20", "--default-stream=per-thread"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _launch_q11(
    partkey_t: torch.Tensor,
    supplycost_t: torch.Tensor,
    availqty_t: torch.Tensor,
    threshold: float,
    n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sorted_keys_t, sorted_values_t, total_t = _EXT.q11_fused_launcher(
        partkey_t, supplycost_t, availqty_t, threshold, n
    )

    # Filter out invalid entries (initialized with max value)
    valid_mask = sorted_keys_t != torch.iinfo(torch.int64).max
    valid_keys = sorted_keys_t[valid_mask]
    valid_values = sorted_values_t[valid_mask]

    # Sum values with same keys (complete grouping)
    unique_keys, inverse = torch.unique(valid_keys, return_inverse=True)
    summed_values = torch.zeros_like(unique_keys, dtype=torch.float64)
    summed_values.scatter_add_(0, inverse, valid_values)

    total_val = total_t.item()
    mask = summed_values > (total_val * threshold)
    filtered_keys = unique_keys[mask]
    filtered_values = summed_values[mask]

    # Sort by value descending
    idx = torch.argsort(filtered_values, descending=True)

    return filtered_keys[idx], filtered_values[idx]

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
    Description:
        Fused CUDA kernel performs per-row multiply-add + block-level reduction.
        Final grouping and HAVING/ORDER BY done in host torch ops.
    Params:
        nation_name (str): nation name filter
        threshold_fraction (float): fractional threshold for HAVING clause
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Early filtering and joins
    subset = df_nation[df_nation["n_name"] == nation_name]
    sup_nat = df_supplier.merge(subset, left_on="s_nationkey", right_on="n_nationkey")
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    # Convert to tensors
    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    n = len(joined)
    keys_t, values_t = _launch_q11(ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction, n)

    return cudf.DataFrame({
        "ps_partkey": keys_t.cpu().numpy().tolist(),
        "value": values_t.cpu().numpy().tolist(),
    })
