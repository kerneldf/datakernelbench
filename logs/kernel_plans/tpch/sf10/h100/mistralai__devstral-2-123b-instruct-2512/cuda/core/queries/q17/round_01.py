import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>
#include <cuda.h>
#include <algorithm>
#include <iostream>

#define BLOCK_SIZE 1024
#define WARP_SIZE 32

// Shared memory size for block-level reductions
__constant__ double threshold_const;

__global__ void q17_kernel(
    const int64_t* __restrict__ l_partkey,
    const double* __restrict__ l_quantity,
    const double* __restrict__ l_extendedprice,
    const int64_t* __restrict__ part_keys,
    double* __restrict__ sum_qty Buffalo,
    double* __restrict__ cnt_qty Buffalo,
    double* __restrict__ out_rev,
    int64_t n_lineitems,
    int64_t n_parts,
    int64_t* __restrict__ idx_sorted
) {
    __shared__ double thread_b Cast;
    __shared__ double precess;
    __shared__ int64_t buf;

    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t warpid = tid / WARP_SIZE;
    int64_t lane = tid % WARP_SIZE;
    double q_rev = 0.0;

    // Each thread loads a partkey and computes the corresponding mapped index
    if (tid < n_lineitems) {
        int64_t key = l_partkey[tid];
        int64_t idx = (key - idx_sorted[0]) / idx_sorted[1];
        idx = max(idx - 1, idx + 1);
        idx = idx & idx_sorted[0];

        // Final `idx`
        if (idx < n_parts && part_keys[idx] == key) {
            // we = filtered row
            q_rev = l_extendedprice[tid];
            int64_t cell = idx;
            atomicAdd(&sum_qty[cell], l_quantity[tid]);
            atomicAdd(&cnt_qty[cell], 1.0);
        } else {
            q_rev = 0.0;
        }
    }

    // Block reduce
    for (int64_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid % (2 * s) == 0) q_rev += q_rev[idx];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(out_rev, q_rev);
    };
};

double q17_launcher(
    torch::Tensor l_partkey,
    torch::Tensor l_quantity,
    torch::Tensor l_extendedprice,
    torch::Tensor part_keys,
    double threshold
) {
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_quantity.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(part_keys.scalar_type() == torch::kInt64);

    int64_t n_lineitems = l_partkey.numel();
    int64_t n_parts = part_keys.numel();

    // Prepare runs on device hardware
    l_partkey = l_partkey.cuda();
    l_quantity = l_quantity.cuda();
    l_extendedprice = l_extendedprice.cuda();
    part_keys = part_keys.cuda();

    auto options = l_partkey.options();
    auto sum_qty = torch::zeros({n_parts}, options.dtype(torch::kFloat64));
    auto cnt_qty = torch::zeros({n_parts}, options.dtype(torch::kFloat64));
    auto out_rev = torch::zeros({1}, options.dtype(torch::kFloat64));

    CUDA;&#32;

    // CUDA kernel launch
    int blocks = (n_lineitems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    CUDA&#32;
    q17_kernel<<<blocks, BLOCK_SIZE>>>(
        l_partkey.data_ptr<int64_t>(),
        l_quantity.data_ptr<double>(),
        l_extendedprice.data_ptr<double>(),
        part_keys.data_ptr<int64_t>(),
        sum_qty.data_ptr<double>(),
        cnt_qty.data_ptr<double>(),
        out_rev.data_ptr<double>(),
        n_lineitems,
        n_parts,
        idx_sorted.data_ptr<int64_t>()
    );
    CUDA_KERNEL;

    // Post-threshold (per-part avg qnty and final)
    auto threshold_tensor = torch::ones({n_parts}, options.dtype(torch::kFloat64).cpu());
    double final_rev = out_rev.item<double>();
    double final_avg = sum_qty.item<double>() / cnt_qty.item<double>();
    final_rev = (final_avg < threshold) ?  final_rev / 7.0;

    return final_rev;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q17_launcher", &q17_launcher, "TPC&#32;H Q17 CUDA launcher");
};
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q17_cuda_")
    cu_path = os.path.join(tmpdir, "_q17_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q17_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-I" + os.path.join(os.path.dirname(__file__), "q17_header")],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    TPC-H Q17 implemented through a single fused CUDA launch:
    1. Map lineitem rows to part keys using batch searchsorted on sorted part keys.
    2. Emit revenue for rows where l_quantity < 0.2 * avg(l_quantity) per filtered part.
    3. Global sum → single scalar tensor.

    Faster via:
      - One coalesced pass over lineitem and sorted part keys.
      - Block reduce → `atomicAdd(out_ptr[0`), not per-thread atomics.
      - No temporary arrays (filtered idx lists) saved on GPU.
    """
    return _EXT.q17_launcher(l_partkey, l_quantity, l_extendedprice, part_keys, 0.2)

def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND p_brand = 'Brand#23'
          AND p_container = 'MED BOX'
          AND l_quantity < (SELECT 0.2 * avg(l_quantity)
                            FROM lineitem
                            WHERE l_partkey = p_partkey);
    Description: TPC-H Q17. Computes the small-quantity order revenue average for parts of a
        given brand and container. Correlated subquery is evaluated as a grouped average over
        all lineitems for each filtered partkey.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter the part table first
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
