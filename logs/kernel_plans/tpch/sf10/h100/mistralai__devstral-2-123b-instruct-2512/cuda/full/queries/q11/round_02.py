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

#define BLOCK_SIZE 1024

__global__ void q11_fused_kernel(
    const int64_t* __restrict__ partkey,
    const double* __restrict__ supplycost,
    const double* __restrict__ availqty,
    int64_t n,
    double* __restrict__ out_values,
    int64_t* __restrict__ out_keys,
    int64_t* __restrict__ out_ngroups,
    double* __restrict__ out_total,
    double min_threshold
) {
    __shared__ double sdata[BLOCK_SIZE];
    __shared__ int64_t skeys[BLOCK_SIZE];
    int lid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + lid;

    double sum = 0.0;
    int64_t key = INT64_MAX;
    if (i < n) {
        key = partkey[i];
        sum = supplycost[i] * availqty[i];
        __threadfence();
    }
    sdata[lid] = sum;
    skeys[lid] = key;
    __syncthreads();

    // Shared segmented reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (lid < s) {
            if (skeys[lid] == skeys[lid + s]) {
                sdata[lid] += sdata[lid + s];
            }
        }
        __syncthreads();
    }

    // Write group to global arrays
    if (lid == 0) {
        if (i < n) {
            out_values[blockIdx.x] = sdata[0];
            out_keys[blockIdx.x] = skeys[0];
            atomicAdd(out_total, sdata[0]);
            atomicAdd(out_ngroups, (int64_t)1);
        }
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
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        auto out_values = torch::empty({blocks}, supplycost.options());
        auto out_keys = torch::empty({blocks}, partkey.options());
        auto out_ngroups = torch::zeros({1}, partkey.options());
        auto out_total = torch::zeros({1}, supplycost.options());
        q11_fused_kernel<<<blocks, BLOCK_SIZE>>>(
            partkey.data_ptr<int64_t>(),
            supplycost.data_ptr<double>(),
            availqty.data_ptr<double>(),
            n,
            out_values.data_ptr<double>(),
            out_keys.data_ptr<int64_t>(),
            out_ngroups.data_ptr<int64_t>(),
            out_total.data_ptr<double>(),
            threshold
        );
        return std::make_tuple(out_values, out_keys, out_ngroups, out_total);
    }, "TPC-H Q11 fused group launcher");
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

def _launch_q11(partkey_t: torch.Tensor, supplycost_t: torch.Tensor, availqty_t: torch.Tensor, threshold: float, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    out_values_t, out_keys_t, out_ngroups_t, out_total_t = _EXT.q11_fused_launcher(
        partkey_t, supplycost_t, availqty_t, threshold, n
    )
    n_groups = out_ngroups_t.item()
    out_values_t = out_values_t[:n_groups]
    out_keys_t = out_keys_t[:n_groups]
    total_val = out_total_t.item()
    mask = out_values_t > (total_val * threshold)
    valid_keys = out_keys_t[mask]
    valid_values = out_values_t[mask]
    _, idx = torch.sort(valid_values, descending=True)
    return valid_keys[idx], valid_values[idx]

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "GERMANY", threshold_fraction: float = 0.0001) -> cudf.DataFrame:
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
    Description: Fused CUDA kernel handles per-row multiply add + block-level grouped reduction in shared memory.
                 HAVING / ORDER BY in host post-processing (compacted output). Targets Hopper sm_90.
    Params:
        nation_name (str): Nation name filter (string compare)
        threshold_fraction (float): Fractional threshold for total revenue HAVING clause
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    filtered_nation = df_nation[df_nation["n_name"] == nation_name]
    sup_nat = df_supplier.merge(filtered_nation, left_on="s_nationkey", right_on="n_nationkey")
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    n = len(joined)
    keys_t, values_t = _launch_q11(ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction, n)

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
