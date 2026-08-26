import os
import tempfile
import torch
import cudf
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Kernel 1: compute per-row value = supplycost * availqty, and accumulate global total.
// Also writes value[i] into out_value[i].
__global__ void compute_value_kernel(
    const double* __restrict__ ps_supplycost,
    const int64_t* __restrict__ ps_availqty,
    double* __restrict__ out_value,
    double* __restrict__ out_total,
    int64_t n
) {
    __shared__ double sdata[BLOCK_SIZE];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double v = 0.0;
    if (idx < n) {
        v = ps_supplycost[idx] * (double)ps_availqty[idx];
        out_value[idx] = v;
    }
    sdata[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out_total, sdata[0]);
}

// Kernel 2: scatter-add of values into grouped_values via inverse index.
__global__ void scatter_add_kernel(
    const int64_t* __restrict__ inverse,
    const double* __restrict__ value,
    double* __restrict__ grouped,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int64_t g = inverse[idx];
    atomicAdd(grouped + g, value[idx]);
}

// Kernel 3: build mask of groups passing HAVING filter.
__global__ void mask_kernel(
    const double* __restrict__ grouped,
    double threshold,
    uint8_t* __restrict__ mask,
    int64_t n_groups
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_groups) return;
    mask[idx] = (grouped[idx] > threshold) ? 1u : 0u;
}

void compute_value_launcher(
    torch::Tensor ps_supplycost,
    torch::Tensor ps_availqty,
    torch::Tensor out_value,
    torch::Tensor out_total
) {
    TORCH_CHECK(ps_supplycost.is_cuda());
    TORCH_CHECK(ps_supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(ps_availqty.scalar_type() == torch::kInt64);
    int64_t n = ps_supplycost.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks == 0) return;
    compute_value_kernel<<<blocks, BLOCK_SIZE>>>(
        ps_supplycost.data_ptr<double>(),
        ps_availqty.data_ptr<int64_t>(),
        out_value.data_ptr<double>(),
        out_total.data_ptr<double>(),
        n
    );
}

void scatter_add_launcher(
    torch::Tensor inverse,
    torch::Tensor value,
    torch::Tensor grouped
) {
    TORCH_CHECK(inverse.scalar_type() == torch::kInt64);
    TORCH_CHECK(value.scalar_type() == torch::kFloat64);
    TORCH_CHECK(grouped.scalar_type() == torch::kFloat64);
    int64_t n = value.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks == 0) return;
    scatter_add_kernel<<<blocks, BLOCK_SIZE>>>(
        inverse.data_ptr<int64_t>(),
        value.data_ptr<double>(),
        grouped.data_ptr<double>(),
        n
    );
}

void mask_launcher(
    torch::Tensor grouped,
    double threshold,
    torch::Tensor mask
) {
    int64_t n = grouped.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks == 0) return;
    mask_kernel<<<blocks, BLOCK_SIZE>>>(
        grouped.data_ptr<double>(),
        threshold,
        mask.data_ptr<uint8_t>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_value", &compute_value_launcher, "Compute per-row value and global total");
    m.def("scatter_add", &scatter_add_launcher, "Scatter add into grouped buffer");
    m.def("mask_gt", &mask_launcher, "Build mask of grouped > threshold");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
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
    Hot path: per-row value, global total, group-by sum, HAVING filter, sort.

    Runs on GPU:
      - Fused per-row value + global total reduction in one CUDA kernel
        (single HBM pass over supplycost & availqty, block-reduced atomic).
      - torch.unique for group keys (cuDF/Torch internal sort-based; avoids
        building a hash table from CUDA).
      - CUDA scatter_add via atomicAdd on grouped buffer (parallel, simple).
      - CUDA mask kernel for HAVING.
      - torch.argsort for ORDER BY DESC.

    Why faster than reference: the value vector and the global total are
    produced together in a single fused pass instead of multiplying once and
    then doing a separate `torch.sum` pass over the same memory. Subsequent
    steps stay on GPU as compact kernels.
    """
    device = ps_supplycost.device
    n = ps_supplycost.numel()

    # Ensure contiguous & correct dtypes
    ps_supplycost = ps_supplycost.contiguous()
    ps_availqty_i64 = ps_availqty.contiguous().to(torch.int64)
    ps_partkey = ps_partkey.contiguous()

    value = torch.empty(n, dtype=torch.float64, device=device)
    total = torch.zeros(1, dtype=torch.float64, device=device)

    if n > 0:
        _EXT.compute_value(ps_supplycost, ps_availqty_i64, value, total)

    # Group-by via unique + inverse (let Torch handle hashing/sorting)
    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    num_groups = unique_keys.shape[0]
    grouped_values = torch.zeros(num_groups, dtype=torch.float64, device=device)

    if n > 0:
        # inverse from torch.unique is int64
        _EXT.scatter_add(inverse.to(torch.int64).contiguous(), value, grouped_values)

    threshold = float(total.item()) * float(threshold_fraction)

    # HAVING via CUDA mask
    mask = torch.empty(num_groups, dtype=torch.uint8, device=device)
    if num_groups > 0:
        _EXT.mask_gt(grouped_values, threshold, mask)
    mask_bool = mask.to(torch.bool)

    filtered_keys = unique_keys[mask_bool]
    filtered_values = grouped_values[mask_bool]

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
