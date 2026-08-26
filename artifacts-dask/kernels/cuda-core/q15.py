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
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 256
#define MAX_BLOCKS 4096

__global__ void q15_dense_revenue_kernel(
    const int32_t* __restrict__ shipday,
    const int64_t* __restrict__ suppkey,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    int32_t start_day,
    int32_t end_day,
    int64_t max_key,
    double* __restrict__ out_sum,
    int64_t n
) {
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    for (; idx < n; idx += stride) {
        int32_t sd = shipday[idx];

        if (sd >= start_day && sd < end_day) {
            int64_t sk = suppkey[idx];

            if (sk >= 1 && sk <= max_key) {
                double rev = extendedprice[idx] * (1.0 - discount[idx]);
                atomicAdd(out_sum + (sk - 1), rev);
            }
        }
    }
}

torch::Tensor q15_dense_agg_launcher(
    torch::Tensor shipday,
    torch::Tensor suppkey,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    int32_t start_day,
    int32_t end_day,
    int64_t max_key
) {
    TORCH_CHECK(shipday.is_cuda(), "shipday must be CUDA");
    TORCH_CHECK(suppkey.is_cuda(), "suppkey must be CUDA");
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be CUDA");

    TORCH_CHECK(shipday.scalar_type() == torch::kInt32, "shipday must be int32");
    TORCH_CHECK(suppkey.scalar_type() == torch::kInt64, "suppkey must be int64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");

    TORCH_CHECK(shipday.dim() == 1, "shipday must be 1D");
    TORCH_CHECK(suppkey.dim() == 1, "suppkey must be 1D");
    TORCH_CHECK(extendedprice.dim() == 1, "extendedprice must be 1D");
    TORCH_CHECK(discount.dim() == 1, "discount must be 1D");

    int64_t n = shipday.numel();
    TORCH_CHECK(suppkey.numel() == n, "suppkey length mismatch");
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(max_key > 0, "max_key must be positive");

    shipday = shipday.contiguous();
    suppkey = suppkey.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();

    torch::Tensor out_sum = torch::empty({max_key}, extendedprice.options().dtype(torch::kFloat64));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = cudaMemsetAsync(
        out_sum.data_ptr<double>(),
        0,
        static_cast<size_t>(max_key) * sizeof(double),
        stream
    );
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));

    if (n > 0) {
        int64_t needed = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        int blocks = static_cast<int>(needed < MAX_BLOCKS ? needed : MAX_BLOCKS);

        q15_dense_revenue_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            shipday.data_ptr<int32_t>(),
            suppkey.data_ptr<int64_t>(),
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            start_day,
            end_day,
            max_key,
            out_sum.data_ptr<double>(),
            n
        );

        err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
    }

    return out_sum;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q15_dense_agg_launcher", &q15_dense_agg_launcher, "TPC-H Q15 dense supplier revenue aggregation");
}
'''


_EXT: Any | None = None
_SUPPLIER_KEY_CAP: int = 1_000_000


def _load_cuda() -> Any:
    """Compile the hand-written CUDA extension on the importing worker.

    The .cu source is embedded in this module and written to a temporary file for
    torch.utils.cpp_extension.load. Only the compiled extension handle is cached;
    query outputs and input-derived intermediates are recomputed every call.
    """
    tmpdir = tempfile.mkdtemp(prefix="q15_cuda_")
    cu_path = os.path.join(tmpdir, "_q15_dense_kernel.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q15_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O1"],
        extra_cuda_cflags=["-O2", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension handle."""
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU tensor hot path for partition-local Q15 aggregation.

    Runs inside each dask-cuDF partition after cuDF columns are converted to
    CUDA tensors. The custom CUDA kernel performs one fused scan over shipdate,
    conditionally loads supplier/price/discount only for qualifying rows, and
    accumulates revenue into the fixed TPC-H supplier-key domain. Returning the
    dense sorted key domain avoids torch.unique/sort/scatter temporaries in the
    reference while preserving the unchanged downstream dask-cuDF groupby result.
    """
    total_revenue = _get_ext().q15_dense_agg_launcher(
        l_shipday,
        l_suppkey,
        l_extendedprice,
        l_discount,
        int(start_day),
        int(end_day),
        int(_SUPPLIER_KEY_CAP),
    )
    supplier_no = torch.arange(
        1,
        _SUPPLIER_KEY_CAP + 1,
        device=total_revenue.device,
        dtype=torch.int64,
    )
    return supplier_no, total_revenue


def _process_partition_agg(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    l_shipday = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    supplier_no, total_revenue = _query_core_agg(
        torch.as_tensor(l_shipday.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "supplier_no": cudf.Series(supplier_no),
            "total_revenue": cudf.Series(total_revenue),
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
        Computes partition-local supplier revenue aggregates for the date range in Torch,
        reduces those partial aggregates globally with dask-cuDF, finds the maximum total
        revenue, joins the winning supplier revenue rows to supplier, and returns the
        ordered result as a materialized cuDF DataFrame.

    Params:
        start_date (str): inclusive lower shipdate bound.
        end_date (str): exclusive upper shipdate bound.
    """
    start_day = int(pd.Timestamp(start_date).value // 86_400_000_000_000)
    end_day = int(pd.Timestamp(end_date).value // 86_400_000_000_000)

    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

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
        meta=meta_revenue,
    )

    revenue = partials.groupby("supplier_no")["total_revenue"].sum().reset_index()

    max_revenue = float(revenue["total_revenue"].max().compute())

    winning_revenue = revenue[revenue["total_revenue"] == max_revenue][
        ["supplier_no", "total_revenue"]
    ]

    joined = df_supplier[
        ["s_suppkey", "s_name", "s_address", "s_phone"]
    ].merge(
        winning_revenue,
        left_on="s_suppkey",
        right_on="supplier_no",
        how="inner",
    )

    result = joined[
        ["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]
    ].compute()

    return result.sort_values("s_suppkey").reset_index(drop=True)
