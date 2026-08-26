from __future__ import annotations

import os
import tempfile
from typing import Any

import cudf
import dask_cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <vector>
#include <pybind11/stl.h>

#define BLOCK_SIZE 256

__global__ void q14_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int8_t* __restrict__ promo_ptr,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double promo_smem[BLOCK_SIZE];
    __shared__ double total_smem[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);

    double promo_acc = 0.0;
    double total_acc = 0.0;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
         idx < n_elements;
         idx += stride) {
        const double price = price_ptr[idx];
        const double disc = discount_ptr[idx];
        const double rev = price * (1.0 - disc);
        total_acc += rev;
        if (promo_ptr[idx] != 0) {
            promo_acc += rev;
        }
    }

    promo_smem[tid] = promo_acc;
    total_smem[tid] = total_acc;
    __syncthreads();

    for (int offset = BLOCK_SIZE / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            promo_smem[tid] += promo_smem[tid + offset];
            total_smem[tid] += total_smem[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_ptr, promo_smem[0]);
        atomicAdd(out_ptr + 1, total_smem[0]);
    }
}

std::vector<double> q14_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor promo
) {
    TORCH_CHECK(price.is_cuda(), "price must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(promo.is_cuda(), "promo must be a CUDA tensor");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(promo.scalar_type() == torch::kInt8, "promo must be int8");
    TORCH_CHECK(price.numel() == discount.numel(), "price and discount length mismatch");
    TORCH_CHECK(price.numel() == promo.numel(), "price and promo length mismatch");

    c10::cuda::CUDAGuard device_guard(price.device());

    price = price.contiguous();
    discount = discount.contiguous();
    promo = promo.contiguous();

    const int64_t n = price.numel();
    auto out = torch::zeros({2}, price.options());

    if (n > 0) {
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, device);

        const int64_t natural_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const int max_blocks = std::max(1, prop.multiProcessorCount * 8);
        const int blocks = static_cast<int>(std::min<int64_t>(natural_blocks, max_blocks));

        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        q14_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            promo.data_ptr<int8_t>(),
            out.data_ptr<double>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    torch::Tensor out_cpu = out.cpu();
    const double* ptr = out_cpu.data_ptr<double>();
    return std::vector<double>{ptr[0], ptr[1]};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher, "TPC-H Q14 promo and total revenue fused CUDA reduction");
}
'''


_CUDA_BUILD_ROOT = tempfile.mkdtemp(prefix="q14_cuda_")
_EXT: Any | None = None


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source on first use."""
    cu_path = os.path.join(_CUDA_BUILD_ROOT, "_q14_kernels.cu")
    build_dir = os.path.join(_CUDA_BUILD_ROOT, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q14_promo_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension; module state stores only compiled code."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_main(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    p_is_promo: torch.Tensor,
) -> tuple[float, float]:
    """
    GPU tensor core for the partition aggregate.

    Runs entirely through the hand-written CUDA extension on already materialized
    1D CUDA tensors. The CUDA kernel fuses projection and both reductions in one
    coalesced pass over joined rows, using block-local shared-memory reductions and
    one atomic add per block for each output sum.
    """
    result = _get_ext().q14_launcher(l_extendedprice, l_discount, p_is_promo)
    return float(result[0]), float(result[1])


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition-local eager stage.

    Runs inside dask-cuDF workers on one joined cuDF partition. It converts only the
    three required columns to CUDA tensors, calls the fused CUDA aggregate, and returns
    a one-row cuDF partial. This avoids the reference's multiple Torch elementwise
    temporaries and redundant date conversion after the dask date filter.
    """
    if len(df_part) == 0:
        return cudf.DataFrame(
            {
                "promo_sum": cudf.Series([0.0], dtype="float64"),
                "total_sum": cudf.Series([0.0], dtype="float64"),
            }
        )

    l_extendedprice = torch.as_tensor(
        df_part["l_extendedprice"].to_cupy(),
        dtype=torch.float64,
    )
    l_discount = torch.as_tensor(
        df_part["l_discount"].to_cupy(),
        dtype=torch.float64,
    )
    p_is_promo = torch.as_tensor(
        df_part["p_is_promo"].to_cupy(),
        dtype=torch.int8,
    )

    promo_sum, total_sum = _query_core_main(l_extendedprice, l_discount, p_is_promo)

    return cudf.DataFrame(
        {
            "promo_sum": cudf.Series([promo_sum], dtype="float64"),
            "total_sum": cudf.Series([total_sum], dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1995-09-01",
    end_date: str = "1995-10-01",
    promo_prefix: str = "PROMO",
) -> float:
    """
    SQL:
        SELECT
            100.00 * sum(
                CASE WHEN p_type LIKE 'PROMO%' THEN
                    l_extendedprice * (1 - l_discount)
                ELSE
                    0
                END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue
        FROM
            lineitem,
            part
        WHERE
            l_partkey = p_partkey
            AND l_shipdate >= date '1995-09-01'
            AND l_shipdate < CAST('1995-10-01' AS date);

    Description:
        Computes TPC-H Q14 promo revenue. dask-cuDF performs the lazy date filter on
        lineitem, builds a compact p_is_promo int8 flag from part.p_type, and executes
        the inner join on part keys. Each joined partition is then processed by a
        partition cuDF wrapper that converts the needed columns to CUDA tensors and
        launches one fused hand-written CUDA reduction for promotional and total
        revenue. The CUDA hot path is faster than the reference Torch plan because it
        eliminates elementwise mask/revenue temporaries, skips the redundant post-join
        date check, performs one memory pass over the joined columns, and reduces with
        shared memory plus one global atomic per block. dask-cuDF finally reduces the
        tiny partial-sum table and returns the Python float.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): lazy TPC-H tables containing lineitem
            and part.
        start_date (str): inclusive lower bound for l_shipdate.
        end_date (str): exclusive upper bound for l_shipdate.
        promo_prefix (str): prefix implementing SQL LIKE 'PROMO%'.
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    df_lineitem_filtered = df_lineitem[
        (df_lineitem["l_shipdate"] >= start_ts) & (df_lineitem["l_shipdate"] < end_ts)
    ][
        ["l_partkey", "l_extendedprice", "l_discount"]
    ]

    df_part_proj = df_part[["p_partkey", "p_type"]]
    df_part_flags = df_part_proj.assign(
        p_is_promo=df_part_proj["p_type"].str.startswith(promo_prefix).astype("int8")
    )[["p_partkey", "p_is_promo"]]

    joined = df_lineitem_filtered.merge(
        df_part_flags,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )[["l_extendedprice", "l_discount", "p_is_promo"]]

    meta = cudf.DataFrame(
        {
            "promo_sum": cudf.Series(dtype="float64"),
            "total_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        meta=meta,
    )

    totals = partials[["promo_sum", "total_sum"]].sum().compute()
    promo_sum = float(totals.loc["promo_sum"])
    total_sum = float(totals.loc["total_sum"])

    if total_sum == 0.0:
        return float("nan")

    return float(100.00 * promo_sum / total_sum)
