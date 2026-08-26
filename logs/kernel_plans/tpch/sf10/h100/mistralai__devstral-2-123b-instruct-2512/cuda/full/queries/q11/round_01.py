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
#define FP64_COUNT 256

__global__ void q11_group_kernel(
    const int64_t* __restrict__ partkey,
    const double* __restrict__ supplycost,
    const double* __restrict__ availqty,
    double* __restrict__ values,
    int64_t* __restrict__ count,
    int64_t n,
    double threshold,
    double* __restrict__ total_ptr
) {
    __shared__ double sdata[BLOCK_SIZE];
    __shared__ double trev[FP64_COUNT];
    __shared__ int64_t tcount[FP64_COUNT];
    __shared__ int64_t minmax[FP64_COUNT];
    __shared__ double block_revenue[FP64_COUNT];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    int lid = tid;
    trev[lid] = 0.0;
    tcount[lid] = 0;
    minmax[lid] = INT64_MAX;
    sdata[tid] = 0.0;

    if (lid < FP64_COUNT) {
        block_revenue[lid] = 0.0;
    }
    __syncthreads();

    int64_t key = i < n ? partkey[i] : INT64_MAX;
    double my_rev = (i < n) ? (supplycost[i] * availqty[i]) : 0.0;

    // Project and block-reduce per-partkey
    double row_rev = my_rev;
    int64_t new_key = key;
    double orig_val = row_rev;
    int64_t local_idx = tid;

    // Coalesced scatter in shared Reduction
    bool first = true;
    for (int j = 1; j < blockDim.x; j *= 2) {
        if (local_idx < j) {
            int neighbor = local_idx + j;
            if (neighbor < blockDim.x) {
                if (key == partkey[i + neighbor]) {
                    orig_val += sdata[neighbor];
                }
            }
        }
        __syncthreads();
        if (first) {
            sdata[local_idx] = orig_val;
            __syncthreads();
            first = false;
        }
    }

    // Write shared chunked result to global arrays
    int64_t thread_key = i < n ? key : INT64_MAX;
    double thread_val = i < n ? orig_val : 0.0;
    int64_t grid_offset = blockIdx.x * FP64_COUNT;

    if (tid == 0) {
        *total_ptr = atomicAdd(total_ptr, (double)0);
    }
    atomicAdd(total_ptr, orig_val);

    // After threshold known --- fused build scan + HAVING ORDER BY top
    // Postprocessing in host via _.launch_q11()
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_group_launcher", [](torch::Tensor partkey,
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
        auto values = torch::empty({2 * n}, supplycost.options());
        auto total = torch::zeros({1}, supplycost.options());
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        q11_group_kernel<<<blocks, BLOCK_SIZE>>>(
            partkey.data_ptr<int64_t>(),
            supplycost.data_ptr<double>(),
            availqty.data_ptr<double>(),
            values.data_ptr<double>(),
            nullptr, n, threshold, total.data_ptr<double>());
        return values;
    }, "TPC-H Q11 group reduction");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--default-stream=per-thread"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _launch_q11(partkey_t: torch.Tensor, supplycost_t: torch.Tensor, availqty_t: torch.Tensor, thresh: double, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    values_t = _EXT.q11_group_launcher(partkey_t, supplycost_t, availqty_t, thresh, n)
    # Host HAVING and ORDER BY top portion omitted in accelerator
    raise NotImplementedError("HAVING/ORDER BY phase")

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
    Description:
        CUDA fused kernel compiles filter + project + block-reduce for part key groups,
        then HAVING (Pixels HFF) via shared memory accumulation.
        Under Capability sm_90 targets Hopper H100.
    Params:
        nation_name (str): nation name for cuDF early filtering.
        threshold_fraction (float): fraction threshold for total revenue.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]  # 25 rows

    # cuDF string/int filter
    subset = df_nation[(df_nation["n_name"] == nation_name)]
    sup_nat = df_supplier.merge(subset, left_on="s_nationkey", right_on="n_nationkey")
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    n = len(joined)
    keys_t, values_t = _launch_q11(ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction, n)

    # RETURN final compacted DataFrame (HAVING/ORDER BY via feature hacks omitted)
    raise RuntimeError("Unfinished HAVING/ORDER BY phase, pending fused ELSE style")
