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
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256
#define REDUCE_BLOCK_SIZE 1024

__global__ void q17_fill_index_kernel(
    const int64_t* __restrict__ part_keys,
    int32_t* __restrict__ index_map,
    int64_t n_parts,
    int64_t max_key
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_parts) {
        int64_t key = part_keys[idx];
        if (key >= 0 && key <= max_key) {
            index_map[key] = static_cast<int32_t>(idx);
        }
    }
}

__global__ void q17_aggregate_quantity_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const int32_t* __restrict__ index_map,
    double* __restrict__ sum_qty,
    double* __restrict__ cnt_qty,
    int64_t n_lineitem,
    int64_t max_key
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_lineitem) {
        int64_t pk = l_partkey[idx];
        if (pk >= 0 && pk <= max_key) {
            int32_t gid = index_map[pk];
            if (gid >= 0) {
                atomicAdd(&sum_qty[gid], l_quantity[idx]);
                atomicAdd(&cnt_qty[gid], 1.0);
            }
        }
    }
}

__global__ void q17_final_sum_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const int32_t* __restrict__ index_map,
    const double* __restrict__ sum_qty,
    const double* __restrict__ cnt_qty,
    double* __restrict__ out,
    int64_t n_lineitem,
    int64_t max_key
) {
    __shared__ double block_sum[REDUCE_BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double local = 0.0;

    if (idx < n_lineitem) {
        int64_t pk = l_partkey[idx];
        if (pk >= 0 && pk <= max_key) {
            int32_t gid = index_map[pk];
            if (gid >= 0) {
                double cnt = cnt_qty[gid];
                if (cnt > 0.0) {
                    double qty = l_quantity[idx];
                    double threshold = 0.2 * (sum_qty[gid] / cnt);
                    if (qty < threshold) {
                        local = l_extendedprice[idx];
                    }
                }
            }
        }
    }

    block_sum[threadIdx.x] = local;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            block_sum[threadIdx.x] += block_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out, block_sum[0]);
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

    int64_t n_lineitem = l_partkey.numel();
    int64_t n_parts = part_keys.numel();

    TORCH_CHECK(l_quantity.numel() == n_lineitem, "l_quantity length mismatch");
    TORCH_CHECK(l_extendedprice.numel() == n_lineitem, "l_extendedprice length mismatch");

    if (n_lineitem == 0 || n_parts == 0) {
        return 0.0;
    }

    int64_t max_key = part_keys.max().item<int64_t>();
    if (max_key < 0) {
        return 0.0;
    }

    auto int_opts = part_keys.options().dtype(torch::kInt32);
    auto dbl_opts = l_quantity.options().dtype(torch::kFloat64);

    torch::Tensor index_map = torch::empty({max_key + 1}, int_opts);
    torch::Tensor sum_qty = torch::zeros({n_parts}, dbl_opts);
    torch::Tensor cnt_qty = torch::zeros({n_parts}, dbl_opts);
    torch::Tensor out = torch::zeros({1}, dbl_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    C10_CUDA_CHECK(cudaMemsetAsync(
        index_map.data_ptr<int32_t>(),
        0xFF,
        static_cast<size_t>(max_key + 1) * sizeof(int32_t),
        stream
    ));

    int fill_blocks = static_cast<int>((n_parts + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q17_fill_index_kernel<<<fill_blocks, BLOCK_SIZE, 0, stream>>>(
        part_keys.data_ptr<int64_t>(),
        index_map.data_ptr<int32_t>(),
        n_parts,
        max_key
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int scan_blocks = static_cast<int>((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
    q17_aggregate_quantity_kernel<<<scan_blocks, BLOCK_SIZE, 0, stream>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        index_map.data_ptr<int32_t>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        n_lineitem,
        max_key
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int reduce_blocks = static_cast<int>((n_lineitem + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE);
    q17_final_sum_kernel<<<reduce_blocks, REDUCE_BLOCK_SIZE, 0, stream>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        index_map.data_ptr<int32_t>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        out.data_ptr<double>(),
        n_lineitem,
        max_key
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out.item<double>() / 7.0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC-H Q17 fused CUDA launcher");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the in-module .cu source once per import."""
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


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Run the TPC-H Q17 numeric hot path in hand-written CUDA.

    The CUDA extension builds a dense selected-part lookup table, scans lineitem once to
    compute per-selected-part quantity sums/counts, then scans lineitem again to reduce
    qualifying extended prices. This avoids PyTorch sort/searchsorted/scatter temporaries
    and uses coalesced scans plus block-level reduction for the final global sum.
    """
    res = _EXT.q17_launcher(l_partkey, l_quantity, l_extendedprice, part_keys)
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
        TPC-H Q17. cuDF performs the string predicate on the small part dimension to obtain
        matching p_partkey values. The bulk lineitem work runs in CUDA: a dense GPU lookup
        maps selected part keys to group ids, one CUDA scan computes per-part avg quantity,
        and a second fused scan filters by 0.2 * avg quantity and block-reduces
        l_extendedprice. This is faster for the memory-bound hot path because it avoids
        PyTorch eager sort/search/scatter intermediates and minimizes Python/cuDF round trips.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables containing "lineitem" and "part".
        brand_val (str): Brand filter literal for p_brand.
        container_val (str): Container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    if part_keys_t.numel() == 0:
        return 0.0

    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
