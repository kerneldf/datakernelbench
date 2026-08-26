import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

#define BLOCK_SIZE 512

template <typename scalar_t>
__global__ void groupby_sum_kernel(
    const int64_t* __restrict__ keys,
    const scalar_t* __restrict__ values,
    int64_t* __restrict__ unique_keys,
    scalar_t* __restrict__ grouped_values,
    size_t n_elements,
    scalar_t threshold,
    bool* __restrict__ merge_flags
) {
    typedef cub::BlockingLoad<int64_t, BLOCK_SIZE> BlockLoadKey;
    typedef cub::BlockingLoad<scalar_t, BLOCK_SIZE> BlockLoadVal;
    __shared__ int64_t s_keys[BLOCK_SIZE];
    __shared__ scalar_t s_vals[BLOCK_SIZE];

    auto block_offset = blockIdx.x * BLOCK_SIZE;
    __shared__ int64_t leader_key[BLOCK_SIZE > 32 ? BLOCK_SIZE / 32 : 1];
    __shared__ scalar_t leader_val[BLOCK_SIZE > 32 ? BLOCK_SIZE / 32 : 1];

    BlockLoadKey(blockKeys).Load(keys + block_offset, s_keys);
    BlockLoadVal(blockVals).Load(values + block_offset, s_vals);
    __syncthreads();

    for (size_t i = threadIdx.x; i < BLOCK_SIZE; i += blockDim.x) {
        merge_flags[i + block_offset] = false;
        leader_key[i / 32] = -1;
        leader_val[i / 32] = scalar_t(0);
    }

    __syncthreads();

    for (size_t i = threadIdx.x; i < BLOCK_SIZE; i += blockDim.x) {
        if (i < BLOCK_SIZE) {
            int64_t key = s_keys[i];
            scalar_t val = s_vals[i];
            int g = i % 32;
            int lp = i / 32;

            if (key != -1) {
                merge_flags[i + block_offset] = true;
                if (leader_key[lp] == -1 || key == leader_key[lp]) {
                    leader_key[lp] = key;
                    leader_val[lp] += val;
                    atomicAdd(&merge_flags[i + block_offset], false);
                } else {
                    // atomic merge
                }
            }
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        for (size_t i = 0; i < BLOCK_SIZE; i++) {
            if (merge_flags[i + block_offset]) {
                int64_t k = s_keys[i];
                scalar_t v = s_vals[i];
                int64_t gidx = -1;
                for (size_t j = 0; j < gridDim.x; j++) {
                    for (size_t ti = 0; ti < BLOCK_SIZE; ti++) {
                        int64_t tmp = atomicCAS(&unique_keys[j * BLOCK_SIZE + ti], int64_t(-1), k);
                        if (tmp == -1) {
                            gidx = j * BLOCK_SIZE + ti;
                            break;
                        }
                    }
                    if (gidx != -1) break;
                }
                if (gidx != -1)
                    atomicAdd(&grouped_values[gidx], v);
            }
        }
    }
}

void compute_core(
    torch::Tensor keys,
    torch::Tensor values,
    torch::Tensor unique_keys,
    torch::Tensor grouped_values,
    float threshold_fraction
) {
    int64_t n = keys.numel();
    auto options = torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA);
    auto merge_flags = torch::empty({n}, options);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "compute_core", [&] {
        groupby_sum_kernel<scalar_t><<<blocks, BLOCK_SIZE, 0, stream>>>(
            keys.data_ptr<int64_t>(),
            values.data_ptr<scalar_t>(),
            unique_keys.data_ptr<int64_t>(),
            grouped_values.data_ptr<scalar_t>(),
            n, static_cast<scalar_t>(threshold_fraction),
            merge_flags.data_ptr<bool>()
        );
    });

    CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_core", &compute_core, "compute_core");
}
'''

def _load_cub_headers():
    from torch._C.cuda import _get_cuda_path
    cuda_path = _get_cuda_path()
    include_paths = [os.path.join(cuda_path, "include")]
    return ' '.join(f'-I{path}' for path in include_paths)

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q11_cuda_")
    cu_path = os.path.join(tmpdir, "_q11_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    cub_headers = _load_cub_headers()
    return load(
        name="q11_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr", cub_headers],
        is_python_module=False,
        verbose=True,
        with_cuda=True,
        build_directory=build_dir
    )

_EXT = _load_cuda()

def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = ps_supplycost * ps_availqty
    unique_keys, _ = torch.unique(ps_partkey, return_counts=True)
    grouped_values = torch.zeros_like(unique_keys, dtype=torch.float64, device=ps_partkey.device)
    total = torch.sum(values)
    threshold = total * threshold_fraction

    unique_keys = torch.full_like(unique_keys, -1, device=unique_keys.device)
    grouped_values = torch.zeros_like(unique_keys, dtype=torch.float64, device=grouped_values.device)

    _EXT.compute_core(ps_partkey, values, unique_keys, grouped_values, threshold_fraction)

    unique_real = torch.as_tensor(unique_keys, dtype=torch.int64).unique()
    grouped_real = torch.zeros_like(unique_real, dtype=torch.float64, device=unique_real.device)
    for i, k in enumerate(unique_real):
        grouped_real[i] = grouped_values[k.item()]

    mask = grouped_real > threshold
    filtered_keys = unique_real[mask]
    filtered_values = grouped_real[mask]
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
