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
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>

#define BLOCK_SIZE 256
#define MAX_BLOCKS 8192

__global__ void q15_dense_revenue_kernel(
    const int32_t* __restrict__ shipday,
    const int64_t* __restrict__ suppkey,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    int32_t start_day,
    int32_t end_day,
    double* __restrict__ totals,
    int64_t n_elements,
    int64_t n_bins
) {
    int64_t stride = (int64_t)blockDim.x * (int64_t)gridDim.x;
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;

    for (; idx < n_elements; idx += stride) {
        int32_t d = shipday[idx];
        if (d >= start_day && d < end_day) {
            int64_t k = suppkey[idx];
            if (k >= 0 && k < n_bins) {
                double rev = extendedprice[idx] * (1.0 - discount[idx]);
                atomicAdd(totals + k, rev);
            }
        }
    }
}

torch::Tensor q15_dense_revenue_launcher(
    torch::Tensor shipday,
    torch::Tensor suppkey,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    int32_t start_day,
    int32_t end_day,
    int64_t n_bins
) {
    TORCH_CHECK(shipday.is_cuda(), "shipday must be a CUDA tensor");
    TORCH_CHECK(suppkey.is_cuda(), "suppkey must be a CUDA tensor");
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");

    TORCH_CHECK(shipday.scalar_type() == torch::kInt32, "shipday must be int32 epoch days");
    TORCH_CHECK(suppkey.scalar_type() == torch::kInt64, "suppkey must be int64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");

    shipday = shipday.contiguous();
    suppkey = suppkey.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();

    int64_t n = shipday.numel();
    TORCH_CHECK(suppkey.numel() == n, "suppkey length mismatch");
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(n_bins > 0, "n_bins must be positive");

    auto totals = torch::zeros({n_bins}, extendedprice.options().dtype(torch::kFloat64));

    if (n == 0) {
        return totals;
    }

    int64_t blocks64 = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blocks = (int)std::min<int64_t>(blocks64, MAX_BLOCKS);
    blocks = std::max(blocks, 1);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q15_dense_revenue_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        shipday.data_ptr<int32_t>(),
        suppkey.data_ptr<int64_t>(),
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        start_day,
        end_day,
        totals.data_ptr<double>(),
        n,
        n_bins
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return totals;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "q15_dense_revenue_launcher",
        &q15_dense_revenue_launcher,
        "TPC-H Q15 dense supplier revenue aggregation (CUDA)"
    );
}
'''


_CUDA_BUILD_ROOT = tempfile.mkdtemp(prefix="q15_cuda_")
_EXT: Any = None


def _load_cuda() -> Any:
    """Write and JIT-compile the CUDA extension on the worker that first needs it."""
    cu_path = os.path.join(_CUDA_BUILD_ROOT, "_q15_kernels.cu")
    build_dir = os.path.join(_CUDA_BUILD_ROOT, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q15_dense_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Lazy-load the CUDA extension so dask can tokenize partition functions safely."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_agg(
    l_shipday: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    start_day: int,
    end_day: int,
    n_supplier_bins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for one lineitem partition.

    The heavy scan/filter/project/grouped aggregation runs in a handwritten CUDA kernel:
    each thread reads shipdate and supplier key coalesced, conditionally loads price and
    discount for rows in the date range, and atomically accumulates into a bounded dense
    supplier-key array.  This replaces the reference's mask materialization, filtered
    temporaries, torch.unique sort, and scatter-add with one fused pass over the fact
    columns.  The small dense result is then compacted on GPU tensors.
    """
    totals = _get_ext().q15_dense_revenue_launcher(
        l_shipday,
        l_suppkey,
        l_extendedprice,
        l_discount,
        int(start_day),
        int(end_day),
        int(n_supplier_bins),
    )

    nz = torch.nonzero(totals != 0.0, as_tuple=False).flatten()
    keys = nz.to(dtype=torch.int64)
    sums = totals[nz]
    return keys, sums


def _process_partition_agg(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    n_supplier_bins: int,
) -> cudf.DataFrame:
    """
    dask-cuDF partition function.

    Runs on one eager cuDF partition on a CUDA worker.  It normalizes datetime64[s]
    shipdates to int32 epoch days, exposes cuDF columns to PyTorch tensors via CuPy
    without host copies, and calls the CUDA tensor core.  It returns compact
    partition-local supplier revenue partials for the small dask/global reduction.
    """
    l_shipday = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    supplier_no, total_revenue = _query_core_agg(
        torch.as_tensor(l_shipday.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
        n_supplier_bins,
    )

    return cudf.DataFrame(
        {
            "supplier_no": cudf.Series(supplier_no),
            "total_revenue": cudf.Series(total_revenue),
        }
    )


def _empty_result_like(df_supplier_cols: cudf.DataFrame) -> cudf.DataFrame:
    """Construct an empty Q15 result with the required column order and dtypes."""
    return cudf.DataFrame(
        {
            "s_suppkey": cudf.Series([], dtype=df_supplier_cols["s_suppkey"].dtype),
            "s_name": cudf.Series([], dtype=df_supplier_cols["s_name"].dtype),
            "s_address": cudf.Series([], dtype=df_supplier_cols["s_address"].dtype),
            "s_phone": cudf.Series([], dtype=df_supplier_cols["s_phone"].dtype),
            "total_revenue": cudf.Series([], dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1996-01-01",
    end_date: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
        WITH revenue AS (
            SELECT
                l_suppkey AS supplier_no,
                sum(l_extendedprice * (1 - l_discount)) AS total_revenue
            FROM
                lineitem
            WHERE
                l_shipdate >= CAST('1996-01-01' AS date)
              AND l_shipdate < CAST('1996-04-01' AS date)
            GROUP BY
                supplier_no
        )
        SELECT
            s_suppkey,
            s_name,
            s_address,
            s_phone,
            total_revenue
        FROM
            supplier,
            revenue
        WHERE
            s_suppkey = supplier_no
            AND total_revenue = (
                SELECT max(total_revenue)
                FROM revenue
            )
        ORDER BY
            s_suppkey;

    Description:
        dask-cuDF orchestrates column pruning, per-partition execution, the optional
        cross-partition supplier revenue reduction, and the final supplier join.  Inside
        each cuDF lineitem partition, datetime columns are converted to int32 epoch days
        and the numeric columns are viewed as GPU tensors.  The hot path is a handwritten
        CUDA kernel that fuses date filtering, revenue projection, and bounded dense
        supplier aggregation into one coalesced scan, avoiding the reference plan's large
        boolean masks, filtered temporaries, torch.unique sort, and scatter-add.  The
        per-partition compact partials are reduced once, the maximum revenue supplier(s)
        are selected, and the small supplier dimension is joined to produce the materialized
        cuDF result.

    Params:
        start_date (str): inclusive lower shipdate bound.
        end_date (str): exclusive upper shipdate bound.
    """
    start_day = int(pd.Timestamp(start_date).value // 86_400_000_000_000)
    end_day = int(pd.Timestamp(end_date).value // 86_400_000_000_000)

    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    supplier_cols = df_supplier[
        ["s_suppkey", "s_name", "s_address", "s_phone"]
    ].compute()
    if len(supplier_cols) == 0:
        return _empty_result_like(supplier_cols)

    max_suppkey = int(supplier_cols["s_suppkey"].max())
    n_supplier_bins = max_suppkey + 1

    meta_revenue = cudf.DataFrame(
        {
            "supplier_no": cudf.Series(dtype="int64"),
            "total_revenue": cudf.Series(dtype="float64"),
        }
    )

    partials = df_lineitem[
        ["l_shipdate", "l_suppkey", "l_extendedprice", "l_discount"]
    ].map_partitions(
        _process_partition_agg,
        start_day,
        end_day,
        n_supplier_bins,
        meta=meta_revenue,
    )

    if df_lineitem.npartitions == 1:
        revenue_cudf = partials.compute()
    else:
        revenue_cudf = (
            partials.groupby("supplier_no")["total_revenue"]
            .sum()
            .reset_index()
            .compute()
        )

    if len(revenue_cudf) == 0:
        return _empty_result_like(supplier_cols)

    max_revenue = revenue_cudf["total_revenue"].max()
    winning_revenue = revenue_cudf[revenue_cudf["total_revenue"] == max_revenue][
        ["supplier_no", "total_revenue"]
    ]

    joined = supplier_cols.merge(
        winning_revenue,
        left_on="s_suppkey",
        right_on="supplier_no",
        how="inner",
    )

    result = joined[
        ["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]
    ]

    return result.sort_values("s_suppkey").reset_index(drop=True)
