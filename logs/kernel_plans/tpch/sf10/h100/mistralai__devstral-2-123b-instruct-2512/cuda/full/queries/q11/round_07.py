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
    int64_t* __restrict__ compact_keys,
    double* __restrict__ compact_values,
    int* __restrict__ ncompact_out,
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

    // Block-local segmented reduction to compact keys
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (skeys[tid] == skeys[tid + s]) {
                sdata[tid] += sdata[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0 && i < n) {
        int g_idx = atomicAdd(ncompact_out, 1);
        compact_keys[g_idx] = skeys[0];
        compact_values[g_idx] = sdata[0];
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
        auto compact_keys = torch::empty({n_blocks}, partkey.options());
        auto compact_values = torch::empty({n_blocks}, supplycost.options());
        auto ncompact = torch::zeros({1}, torch::kInt32).cuda();
        auto total = torch::zeros({1}, supplycost.options());
        q11_fused_kernel<<<n_blocks, BLOCK_SIZE>>>(
            partkey.data_ptr<int64_t>(),
            supplycost.data_ptr<double>(),
            availqty.data_ptr<double>(),
            n,
            compact_keys.data_ptr<int64_t>(),
            compact_values.data_ptr<double>(),
            ncompact.data_ptr<int>(),
            total.data_ptr<double>());
        return std::make_tuple(compact_keys, compact_values, ncompact, total);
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
    compact_keys_t, compact_values_t, ncompact_t, total_t = _EXT.q11_fused_launcher(
        partkey_t, supplycost_t, availqty_t, threshold, n
    )
    n_groups = ncompact_t.item()

    # Handle empty result case
    if n_groups == 0 or torch.sum(total_t) == 0:
        return torch.empty(0, dtype=torch.int64, device=partkey_t.device), torch.empty(0, dtype=torch.float64, device=partkey_t.device)

    # Filter out invalid keys (initialization value) that might be present
    MAX_INT64 = torch.iinfo(torch.int64).max
    valid_mask = compact_keys_t[:n_groups] != MAX_INT64
    valid_keys = compact_keys_t[:n_groups][valid_mask]
    valid_values = compact_values_t[:n_groups][valid_mask]

    total_val = total_t.item()
    mask = valid_values > (total_val * threshold)
    filtered_keys = valid_keys[mask]
    filtered_values = valid_values[mask]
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
        CUDA fused kernel computes per-row multiply-add + block-level grouped reduction,
        then HAVING/ORDER BY in host tensor ops (compacted device results).
        Targets Hopper sm_90 and uses atomicAdd on int32_t via shared reduction.
        Handles empty result case and filters out invalid keys explicitly.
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

    # Convert to tensors only if we have data
    if len(joined) == 0:
        return cudf.DataFrame({
            "ps_partkey": cudf.Series([], dtype="int64"),
            "value": cudf.Series([], dtype="float64")
        })

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    n = len(joined)
    keys_t, values_t = _launch_q11(ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction, n)

    return cudf.DataFrame({
        "ps_partkey": keys_t.cpu().numpy().tolist(),
        "value": values_t.cpu().numpy().tolist(),
    })
