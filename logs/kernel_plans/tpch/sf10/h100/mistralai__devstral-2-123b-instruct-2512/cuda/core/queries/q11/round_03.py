import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define MAX_UNIQUE 8000000

__global__ void groupby_sum_kernel(
    const int64_t* __restrict__ keys,
    const double* __restrict__ values,
    double* __restrict__ out_values,
    size_t n
) {
    __shared__ int64_t s_keys[BLOCK_SIZE];
    __shared__ double s_vals[BLOCK_SIZE];
    __shared__ int64_t s_uniq[BLOCK_SIZE];
    __shared__ double s_sums[BLOCK_SIZE];

    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;

    if (idx < n) {
        s_keys[tid] = keys[idx];
        s_vals[tid] = values[idx];
    } else {
        s_keys[tid] = -1;
        s_vals[tid] = 0.0;
    }

    __syncthreads();

    int64_t key = s_keys[tid];
    double val = s_vals[tid];

    int64_t&q = s_uniq[tid];
    double&q_val = s_sums[tid];

    q = -1;
    q_val = 0.0;

    if (key != -1) {
        bool leader = true;
        for (int i = 0; i < blockDim.x; i++) {
            if (s_keys[i] == key && i < tid) {
                leader = false;
                break;
            }
        }

        if (leader) {
            q = key;
            q_val = val;
            for (int i = 0; i < blockDim.x; i++) {
                if (s_keys[i] == key && i != tid) {
                    q_val += s_vals[i];
                    s_keys[i] = -1;
                }
            }
        }
    }

    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < blockDim.x; i++) {
            if (s_uniq[i] != -1) {
                size_t global_idx = s_uniq[i] % MAX_UNIQUE;
                atomicAdd(&out_values[global_idx], s_sums[i]);
            }
        }
    }
}

void groupby_sum_launcher(
    torch::Tensor keys,
    torch::Tensor values,
    torch::Tensor out_values,
    size_t n
) {
    int64_t n_elements = n;
    int64_t grid_x = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

    AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "groupby_sum', [&] {
        groupby_sum_kernel<<<grid_x, BLOCK_SIZE>>>(
            keys.data_ptr<int64_t>(),
            values.data_ptr<double>(),
            out_values.data_ptr<double>(),
            n_elements
        );
    });

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("groupby_sum_launcher", &groupby_sum_launcher, "groupby_sum_launcher");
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
    values = ps_supplycost * ps_availqty
    total = torch.sum(values)
    threshold = total * threshold_fraction

    max_unique = 8000000
    out_values = torch.zeros(max_unique, dtype=torch.float64, device=ps_partkey.device)

    _EXT.groupby_sum_launcher(ps_partkey, values, out_values, ps_partkey.numel())

    unique_mask = (out_values != 0.0)
    unique_indices = unique_mask.nonzero(as_tuple=True)[0]
    unique_keys = torch.zeros_like(unique_indices, dtype=torch.int64, device=ps_partkey.device)
    unique_values = out_values[unique_indices]

    for i, idx in enumerate(unique_indices):
        unique_keys[i] = idx + 1

    mask = unique_values > threshold
    filtered_keys = unique_keys[mask]
    filtered_values = unique_values[mask]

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

    filtered_nation = df_nation[df_nation["n_name"] == nation_name]
    sup_nat = df_supplier.merge(filtered_nation, left_on="s_nationkey", right_on="n_nationkey")
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    keys_t, values_t = _query_core(ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction)

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
