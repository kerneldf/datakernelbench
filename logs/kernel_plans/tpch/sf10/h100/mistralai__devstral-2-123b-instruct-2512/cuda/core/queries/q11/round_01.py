import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_atomic.h>

#define BLOCK_SIZE 1024

__global__ void groupby_sum_kernel(
    const int64_t* __restrict__ keys,
    const double* __restrict__ values,
    int64_t* __restrict__ unique_keys,
    double* __restrict__ grouped_values,
    int64_t n_elements,
    double threshold
) {
    __shared__ int64_t s_keys[BLOCK_SIZE];
    __shared__ double s_vals[BLOCK_SIZE];
    __shared__ double block_stash[BLOCK_SIZE];

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tid = threadIdx.x;

    if (idx < n_elements) {
        s_keys[tid] = keys[idx];
        s_vals[tid] = values[idx];
    } else {
        s_keys[tid] = -1;
        s_vals[tid] = 0.0;
    }

    __syncthreads();

    block_stash[tid] = 0.0;
    __syncthreads();

    for (int k = 0; k < BLOCK_SIZE; k++) {
        int64_t key = s_keys[k];
        double val = s_vals[k];

        if (key == -1) continue;

        int target = tid;
        if (key % 2 == 0) { target = (tid + 1) % BLOCK_SIZE; }

        if (target == 0) {
            for (int i = 1; i < BLOCK_SIZE; ++i) {
                if (s_keys[i] == key) { s_vals[0] += s_vals[i]; s_keys[i] = -1; }
            }
        }

        __syncthreads();

        if (key == s_keys[target]) {
            block_stash[target] += val;
        }
    }

    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < BLOCK_SIZE; i++) {
            if (s_keys[i] != -1) {
                int64_t uk = s_keys[i];
                double sum = block_stash[i];
                int global_idx = 0;

                bool found = false;
                for (int j = 0; j < gridDim.x * BLOCK_SIZE; j++) {
                    if (atomicCAS(&unique_keys[j], -1, uk) == -1) {
                        global_idx = j;
                        found = true;
                        break;
                    }
                }

                if (found) {
                    atomicAdd(&grouped_values[global_idx], sum);
                }
            }
        }
    }
}

void q11_launcher(
    torch::Tensor ps_partkey,
    torch::Tensor ps_supplycost,
    torch::Tensor ps_availqty,
    torch::Tensor unique_keys,
    torch::Tensor grouped_values,
    double threshold_fraction
) {
    TORCH_CHECK(ps_partkey.scalar_type() == torch::kInt64, "ps_partkey must be int64");
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64, "ps_supplycost must be float64");
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kFloat64, "ps_availqty must be float64");
    TORCH_CHECK(unique_keys.scalar_type() == torch::kInt64, "unique_keys must be int64");
    TORCH_CHECK(grouped_values.scalar_type() == torch::kFloat64, "grouped_values must be float64");

    auto ps_partkey_cuda = ps_partkey.contiguous().cuda();
    auto ps_supplycost_cuda = ps_supplycost.contiguous().cuda();
    auto ps_availqty_cuda = ps_availqty.contiguous().cuda();
    auto unique_keys_cuda = unique_keys.contiguous().cuda();
    auto grouped_values_cuda = grouped_values.contiguous().cuda();

    int64_t n = ps_partkey.numel();
    int64_t unique_count = unique_keys.numel();
    int64_t threshold = static_cast<int64_t>(n * threshold_fraction);

    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto values = torch::mul(ps_supplycost_cuda, ps_availqty_cuda);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    float* unique_keys_ptr = reinterpret_cast<float*>(unique_keys_cuda.data_ptr<int64_t>());
    float* grouped_values_ptr = grouped_values_cuda.data_ptr<float>();

    groupby_sum_kernel<<<blocks, BLOCK_SIZE>>>(
        ps_partkey_cuda.data_ptr<int64_t>(),
        values.data_ptr<double>(),
        unique_keys_cuda.data_ptr<int64_t>(),
        grouped_values_cuda.data_ptr<double>(),
        n,
        threshold
    );

    CUDA_CHECK(cudaError_t err = cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("groupby_sum_launcher", &q11_launcher, "TPC-H Q11 PART Key GroupBy (CUDA)");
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
    n = ps_partkey.numel()
    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    grouped_values = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=ps_partkey.device)
    values = ps_supplycost * ps_availqty
    total = values.sum()
    threshold = total * threshold_fraction

    _EXT.groupby_sum_launcher(
        ps_partkey, ps_supplycost, ps_availqty,
        unique_keys, grouped_values, threshold_fraction
    )

    mask = grouped_values > threshold
    filtered_keys = unique_keys[mask]
    filtered_values = grouped_values[mask]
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
