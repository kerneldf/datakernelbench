import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Pass 1: compute total = sum(ps_supplycost * ps_availqty) over filtered rows.
// Also writes per-row value into a buffer for reuse in pass 2.
__global__ void q11_total_kernel(
    const double*  __restrict__ supplycost,
    const int64_t* __restrict__ availqty,
    double*        __restrict__ value_out,
    double*        __restrict__ total_out,
    int64_t n_elements
) {
    __shared__ double s[BLOCK_SIZE];
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double v = 0.0;
    if (idx < n_elements) {
        v = supplycost[idx] * (double)availqty[idx];
        value_out[idx] = v;
    }
    s[threadIdx.x] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(total_out, s[0]);
}

// Pass 2: scatter per-row value into per-partkey accumulator using inverse indices.
__global__ void q11_scatter_kernel(
    const int64_t* __restrict__ inverse,
    const double*  __restrict__ value,
    double*        __restrict__ grouped,
    int64_t n_elements
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    int64_t g = inverse[idx];
    atomicAdd(&grouped[g], value[idx]);
}

// Pass 3: HAVING filter — count surviving groups and produce a flag mask.
__global__ void q11_filter_kernel(
    const double* __restrict__ grouped,
    double threshold,
    uint8_t* __restrict__ keep,
    int64_t n_groups
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_groups) return;
    keep[idx] = (grouped[idx] > threshold) ? 1u : 0u;
}

void q11_compute_value_and_total(
    torch::Tensor supplycost,
    torch::Tensor availqty,
    torch::Tensor value_out,
    torch::Tensor total_out
) {
    TORCH_CHECK(supplycost.scalar_type() == torch::kFloat64);
    TORCH_CHECK(availqty.scalar_type() == torch::kInt64);
    TORCH_CHECK(value_out.scalar_type() == torch::kFloat64);
    TORCH_CHECK(total_out.scalar_type() == torch::kFloat64);
    supplycost = supplycost.contiguous();
    availqty = availqty.contiguous();
    int64_t n = supplycost.numel();
    if (n == 0) return;
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q11_total_kernel<<<blocks, BLOCK_SIZE>>>(
        supplycost.data_ptr<double>(),
        availqty.data_ptr<int64_t>(),
        value_out.data_ptr<double>(),
        total_out.data_ptr<double>(),
        n
    );
}

void q11_scatter(
    torch::Tensor inverse,
    torch::Tensor value,
    torch::Tensor grouped
) {
    TORCH_CHECK(inverse.scalar_type() == torch::kInt64);
    TORCH_CHECK(value.scalar_type() == torch::kFloat64);
    TORCH_CHECK(grouped.scalar_type() == torch::kFloat64);
    inverse = inverse.contiguous();
    value = value.contiguous();
    int64_t n = inverse.numel();
    if (n == 0) return;
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q11_scatter_kernel<<<blocks, BLOCK_SIZE>>>(
        inverse.data_ptr<int64_t>(),
        value.data_ptr<double>(),
        grouped.data_ptr<double>(),
        n
    );
}

torch::Tensor q11_having_mask(
    torch::Tensor grouped,
    double threshold
) {
    TORCH_CHECK(grouped.scalar_type() == torch::kFloat64);
    grouped = grouped.contiguous();
    int64_t n = grouped.numel();
    auto keep = torch::empty({n}, torch::dtype(torch::kUInt8).device(grouped.device()));
    if (n == 0) return keep;
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q11_filter_kernel<<<blocks, BLOCK_SIZE>>>(
        grouped.data_ptr<double>(),
        threshold,
        keep.data_ptr<uint8_t>(),
        n
    );
    return keep;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q11_compute_value_and_total", &q11_compute_value_and_total,
          "Compute per-row value=supplycost*availqty and global total.");
    m.def("q11_scatter", &q11_scatter,
          "Scatter-add values into grouped accumulator by inverse indices.");
    m.def("q11_having_mask", &q11_having_mask,
          "Produce uint8 mask of groups whose value > threshold.");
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
    GPU hot path:
      - CUDA kernel computes per-row value and global total in one fused pass.
      - torch.unique builds (unique_keys, inverse).
      - CUDA kernel scatter-adds values into per-group accumulator.
      - CUDA kernel emits HAVING mask; final compaction + sort done with torch.
    """
    device = ps_partkey.device
    n = ps_partkey.numel()

    value = torch.empty(n, dtype=torch.float64, device=device)
    total = torch.zeros(1, dtype=torch.float64, device=device)
    _EXT.q11_compute_value_and_total(ps_supplycost, ps_availqty, value, total)

    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    grouped = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=device)
    _EXT.q11_scatter(inverse, value, grouped)

    threshold = (total * threshold_fraction).item()
    keep_u8 = _EXT.q11_having_mask(grouped, float(threshold))
    mask = keep_u8.to(torch.bool)

    filtered_keys = unique_keys[mask]
    filtered_values = grouped[mask]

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

    Description:
      - cuDF performs the small dim filter (nation) and the two joins
        (supplier ⋈ nation, partsupp ⋈ supplier+nation).
      - Hot path on GPU is the per-row product, the global sum, the per-group
        accumulation, and the HAVING filter. These are implemented as three
        small CUDA kernels (fused product+total, scatter-add, threshold mask)
        operating on contiguous fp64/int64 tensors with block-level reductions
        and one atomicAdd per block for the global total — fewer HBM passes
        than the eager torch reference.

    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    filtered_nation = df_nation[df_nation["n_name"] == nation_name]
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.int64)

    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
