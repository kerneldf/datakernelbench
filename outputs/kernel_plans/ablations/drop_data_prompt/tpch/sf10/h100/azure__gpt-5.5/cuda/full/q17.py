import os
import tempfile
from typing import Any

import cudf
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024

__device__ __forceinline__ int64_t lower_bound_i64(
    const int64_t* __restrict__ keys,
    int64_t n_keys,
    int64_t value
) {
    int64_t lo = 0;
    int64_t hi = n_keys;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t mid_val = keys[mid];
        if (mid_val < value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__global__ void q17_sum_count_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const int64_t* __restrict__ part_keys,
    int64_t n_rows,
    int64_t n_parts,
    double* __restrict__ sum_qty,
    double* __restrict__ cnt_qty
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_rows) {
        return;
    }

    int64_t key = l_partkey[idx];
    int64_t pos = lower_bound_i64(part_keys, n_parts, key);
    if (pos < n_parts && part_keys[pos] == key) {
        double q = l_quantity[idx];
        atomicAdd(sum_qty + pos, q);
        atomicAdd(cnt_qty + pos, 1.0);
    }
}

__global__ void q17_revenue_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const int64_t* __restrict__ part_keys,
    const double* __restrict__ sum_qty,
    const double* __restrict__ cnt_qty,
    int64_t n_rows,
    int64_t n_parts,
    double* __restrict__ out
) {
    __shared__ double block_total[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    double my_total = 0.0;

    if (idx < n_rows) {
        int64_t key = l_partkey[idx];
        int64_t pos = lower_bound_i64(part_keys, n_parts, key);

        if (pos < n_parts && part_keys[pos] == key) {
            double c = cnt_qty[pos];
            if (c > 0.0) {
                double q = l_quantity[idx];
                double threshold = 0.2 * (sum_qty[pos] / c);
                if (q < threshold) {
                    my_total = l_extendedprice[idx];
                }
            }
        }
    }

    block_total[tid] = my_total;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            block_total[tid] += block_total[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out, block_total[0]);
    }
}

double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor part_keys
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(part_keys.scalar_type() == torch::kInt64, "part_keys must be int64");
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64, "l_quantity must be float64");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_partkey.numel() == l_quantity.numel(), "l_partkey and l_quantity length mismatch");
    TORCH_CHECK(l_partkey.numel() == l_extendedprice.numel(), "l_partkey and l_extendedprice length mismatch");

    if (!l_partkey.is_cuda()) {
        l_partkey = l_partkey.to(torch::kCUDA);
    }
    if (!l_quantity.is_cuda()) {
        l_quantity = l_quantity.to(torch::kCUDA);
    }
    if (!l_extendedprice.is_cuda()) {
        l_extendedprice = l_extendedprice.to(torch::kCUDA);
    }
    if (!part_keys.is_cuda()) {
        part_keys = part_keys.to(torch::kCUDA);
    }

    l_partkey = l_partkey.contiguous();
    l_quantity = l_quantity.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    part_keys = part_keys.contiguous();

    int64_t n_rows = l_partkey.numel();
    int64_t n_parts = part_keys.numel();

    if (n_rows == 0 || n_parts == 0) {
        return 0.0;
    }

    auto dbl_opts = l_quantity.options().dtype(torch::kFloat64);
    torch::Tensor sum_qty = torch::zeros({n_parts}, dbl_opts);
    torch::Tensor cnt_qty = torch::zeros({n_parts}, dbl_opts);
    torch::Tensor out = torch::zeros({1}, dbl_opts);

    int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q17_sum_count_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        part_keys.data_ptr<int64_t>(),
        n_rows,
        n_parts,
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    q17_revenue_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        part_keys.data_ptr<int64_t>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        n_rows,
        n_parts,
        out.data_ptr<double>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out.item<double>() / 7.0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 avg_yearly fused CUDA launcher");
}
'''


def _load_cuda() -> Any:
    """
    Compile and load the handwritten CUDA extension at module import.

    The .cu source contains the GPU hot path: two coalesced lineitem scans.  The first
    CUDA kernel computes per-filtered-part sum/count quantities, and the second CUDA
    kernel applies the correlated-average predicate and block-reduces revenue.  This
    avoids PyTorch searchsorted masks, scatter temporaries, and materialized filtered
    lineitem arrays.
    """
    tmpdir = tempfile.mkdtemp(prefix="q17_cuda_")
    cu_path = os.path.join(tmpdir, "_q17_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q17_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _launch_q17(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> float:
    """
    Launch the CUDA Q17 hot path.

    Runs on GPU through the compiled CUDA extension.  The kernels scan lineitem twice
    with binary-search membership against the cuDF-sorted filtered part keys.  Quantity
    and price columns are loaded only after part membership checks where possible, which
    is beneficial because this query is primarily memory-bandwidth bound.
    """
    return float(_EXT.q17_launcher(l_partkey, l_quantity, l_extendedprice, part_keys))


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute TPC-H Q17 using handwritten CUDA for the bulk GPU work.

    Inputs are GPU tensors produced from cuDF columns.  The CUDA extension replaces the
    reference eager PyTorch sort/searchsorted/scatter/filter pipeline with two fused
    scan kernels and block-level reductions, reducing intermediate allocations and
    Python/PyTorch kernel launches.
    """
    if part_keys.numel() == 0 or l_partkey.numel() == 0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_quantity.device)
    res = _launch_q17(l_partkey, l_quantity, l_extendedprice, part_keys)
    return torch.tensor(res, dtype=torch.float64, device=l_quantity.device)


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM
            lineitem,
            part
        WHERE
            p_partkey = l_partkey
            AND p_brand = 'Brand#23'
            AND p_container = 'MED BOX'
            AND l_quantity < (
                SELECT
                    0.2 * avg(l_quantity)
                FROM
                    lineitem
                WHERE
                    l_partkey = p_partkey);

    Description:
        TPC-H Q17.  cuDF performs the small string filter on the part table and sorts
        the surviving p_partkey values.  The memory-bound lineitem work runs in the
        handwritten CUDA extension: one GPU scan computes per-part quantity sums/counts,
        and a second GPU scan applies the correlated average threshold and reduces
        l_extendedprice.  This is faster than the reference PyTorch plan because it
        avoids materialized boolean masks, selected-row tensors, scatter temporaries,
        and multiple eager tensor kernels on the hot lineitem path.

    Params:
        tables (dict[str, cudf.DataFrame]): Input tables containing "lineitem" and
            "part".
        brand_val (str): Brand filter literal for p_brand.
        container_val (str): Container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    if len(df_part_f) == 0:
        return 0.0

    part_keys_s = df_part_f["p_partkey"].sort_values()

    part_keys_t = torch.as_tensor(part_keys_s.to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(),
        dtype=torch.float64,
    )

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
