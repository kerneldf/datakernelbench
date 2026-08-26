import os
import tempfile
from typing import Any

import torch
import cudf
import dask_cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void q14_kernel(
    const int32_t* __restrict__ shipdate_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int8_t* __restrict__ promo_ptr,
    int32_t start_day,
    int32_t end_day,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double promo_smem[BLOCK_SIZE];
    __shared__ double total_smem[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    double my_promo = 0.0;
    double my_total = 0.0;

    if (idx < n_elements) {
        const int32_t sd = shipdate_ptr[idx];
        if ((sd >= start_day) && (sd < end_day)) {
            const double price = price_ptr[idx];
            const double disc = discount_ptr[idx];
            const double revenue = price * (1.0 - disc);
            my_total = revenue;
            if (promo_ptr[idx] != static_cast<int8_t>(0)) {
                my_promo = revenue;
            }
        }
    }

    promo_smem[tid] = my_promo;
    total_smem[tid] = my_total;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            promo_smem[tid] += promo_smem[tid + stride];
            total_smem[tid] += total_smem[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_ptr, promo_smem[0]);
        atomicAdd(out_ptr + 1, total_smem[0]);
    }
}

torch::Tensor q14_launcher(
    torch::Tensor l_shipdate_day,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor p_is_promo,
    int64_t start_day,
    int64_t end_day
) {
    TORCH_CHECK(l_shipdate_day.is_cuda(), "l_shipdate_day must be a CUDA tensor");
    TORCH_CHECK(l_extendedprice.is_cuda(), "l_extendedprice must be a CUDA tensor");
    TORCH_CHECK(l_discount.is_cuda(), "l_discount must be a CUDA tensor");
    TORCH_CHECK(p_is_promo.is_cuda(), "p_is_promo must be a CUDA tensor");

    TORCH_CHECK(l_shipdate_day.scalar_type() == torch::kInt32, "l_shipdate_day must be int32");
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(p_is_promo.scalar_type() == torch::kInt8, "p_is_promo must be int8");

    TORCH_CHECK(l_shipdate_day.dim() == 1, "l_shipdate_day must be 1D");
    TORCH_CHECK(l_extendedprice.dim() == 1, "l_extendedprice must be 1D");
    TORCH_CHECK(l_discount.dim() == 1, "l_discount must be 1D");
    TORCH_CHECK(p_is_promo.dim() == 1, "p_is_promo must be 1D");

    const int64_t n = l_shipdate_day.numel();
    TORCH_CHECK(l_extendedprice.numel() == n, "l_extendedprice length mismatch");
    TORCH_CHECK(l_discount.numel() == n, "l_discount length mismatch");
    TORCH_CHECK(p_is_promo.numel() == n, "p_is_promo length mismatch");

    l_shipdate_day = l_shipdate_day.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    p_is_promo = p_is_promo.contiguous();

    auto out = torch::zeros({2}, l_extendedprice.options());

    if (n > 0) {
        const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q14_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            l_shipdate_day.data_ptr<int32_t>(),
            l_extendedprice.data_ptr<double>(),
            l_discount.data_ptr<double>(),
            p_is_promo.data_ptr<int8_t>(),
            static_cast<int32_t>(start_day),
            static_cast<int32_t>(end_day),
            out.data_ptr<double>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher, "TPC-H Q14 promo and total revenue fused CUDA reduction");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source on first use.

    This host-side helper writes the device code to a real temporary file because
    PyTorch's CUDA extension loader invokes nvcc on filesystem sources. It is
    intentionally lazy so dask can tokenize/import the module before any CUDA
    build state exists on workers.
    """
    tmpdir = tempfile.mkdtemp(prefix="q14_cuda_")
    cu_path = os.path.join(tmpdir, "_q14_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q14_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT: Any = None


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension module.

    Only compiled code is cached in module state; no query results or
    input-derived intermediates are cached across calls.
    """
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core(
    l_shipdate_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    p_is_promo: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the numeric hot path as one fused CUDA reduction over GPU tensors.

    The dask/cuDF layers still perform the lazy date filter, part flag creation,
    join, and partition materialization. Inside each eager partition, this core
    consumes 1D CUDA tensors and performs date predicate evaluation, revenue
    projection, promotional conditional aggregation, and total aggregation in a
    single coalesced pass. A block-level shared-memory tree reduction emits one
    atomic add per block per aggregate, avoiding the multiple Torch temporary
    masks and passes used by the reference implementation.
    """
    out = _get_ext().q14_launcher(
        l_shipdate_day,
        l_extendedprice,
        l_discount,
        p_is_promo,
        int(start_day),
        int(end_day),
    )
    return out[0], out[1]


def _process_partition(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    promo_sum, total_sum = _query_core(
        torch.as_tensor(ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["p_is_promo"].to_cupy(), dtype=torch.int8),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "promo_sum": cudf.Series([float(promo_sum.item())], dtype="float64"),
            "total_sum": cudf.Series([float(total_sum.item())], dtype="float64"),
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
        Computes TPC-H Q14 promo revenue. The lineitem table is date-filtered lazily in
        dask-cudf, the part table is projected to a compact integer promo flag, and the
        join is performed lazily in dask-cudf. Each joined partition is then reduced in
        Torch to two local sums: promotional revenue and total revenue. The small partial
        sums are globally reduced in dask-cudf and converted to the final Python float.

    Params:
        start_date (str): inclusive lower bound for l_shipdate.
        end_date (str): exclusive upper bound for l_shipdate.
        promo_prefix (str): prefix implementing SQL LIKE 'PROMO%'.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    df_lineitem = df_lineitem[
        (df_lineitem["l_shipdate"] >= start_ts) & (df_lineitem["l_shipdate"] < end_ts)
    ][
        ["l_partkey", "l_shipdate", "l_extendedprice", "l_discount"]
    ]

    df_part_flags = df_part[["p_partkey", "p_type"]].assign(
        p_is_promo=df_part["p_type"].str.startswith(promo_prefix).astype("int8")
    )[["p_partkey", "p_is_promo"]]

    joined = df_lineitem.merge(
        df_part_flags,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )[["l_shipdate", "l_extendedprice", "l_discount", "p_is_promo"]]

    meta = cudf.DataFrame(
        {
            "promo_sum": cudf.Series(dtype="float64"),
            "total_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition,
        start_day,
        end_day,
        meta=meta,
    )

    totals = partials[["promo_sum", "total_sum"]].sum().compute()
    promo_sum = float(totals.loc["promo_sum"])
    total_sum = float(totals.loc["total_sum"])

    if total_sum == 0.0:
        return float("nan")

    return float(100.00 * promo_sum / total_sum)
