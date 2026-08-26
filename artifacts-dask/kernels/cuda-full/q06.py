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

#define BLOCK_SIZE 1024
#define MAX_BLOCKS 4096

__global__ void q6_revenue_kernel(
    const int32_t* __restrict__ shipdate_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ quantity_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double block_revenue[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + tid;

    double my_rev = 0.0;

    for (; idx < n_elements; idx += stride) {
        const int32_t sd = shipdate_ptr[idx];

        if (sd >= date_lo && sd < date_hi) {
            const double disc = discount_ptr[idx];

            if (disc >= disc_lo && disc <= disc_hi) {
                const double qty = quantity_ptr[idx];

                if (qty < qty_hi) {
                    my_rev += price_ptr[idx] * disc;
                }
            }
        }
    }

    block_revenue[tid] = my_rev;
    __syncthreads();

    for (int s = BLOCK_SIZE >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            block_revenue[tid] += block_revenue[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_ptr, block_revenue[0]);
    }
}

double q6_revenue_launcher(
    torch::Tensor shipdate_days,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor quantity,
    int32_t date_lo,
    int32_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi
) {
    TORCH_CHECK(shipdate_days.is_cuda(), "shipdate_days must be a CUDA tensor");
    TORCH_CHECK(price.is_cuda(), "price must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(quantity.is_cuda(), "quantity must be a CUDA tensor");

    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");

    const int64_t n = shipdate_days.numel();
    TORCH_CHECK(price.numel() == n, "price length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(quantity.numel() == n, "quantity length mismatch");

    if (n == 0) {
        return 0.0;
    }

    const c10::cuda::CUDAGuard device_guard(shipdate_days.device());

    shipdate_days = shipdate_days.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();
    quantity = quantity.contiguous();

    auto out = torch::zeros({1}, price.options());

    const int64_t needed_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int blocks = static_cast<int>(std::min<int64_t>(needed_blocks, MAX_BLOCKS));

    q6_revenue_kernel<<<blocks, BLOCK_SIZE, 0, at::cuda::getCurrentCUDAStream()>>>(
        shipdate_days.data_ptr<int32_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        quantity.data_ptr<double>(),
        date_lo,
        date_hi,
        disc_lo,
        disc_hi,
        qty_hi,
        out.data_ptr<double>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q6_revenue_launcher", &q6_revenue_launcher, "TPC-H Q6 fused CUDA revenue launcher");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the embedded CUDA source on the local worker process.

    The compiled extension is module state only; it contains no query result or
    input-derived cache. Compilation is lazy so dask can import/tokenize this
    module before any CUDA build work is performed.
    """
    tmpdir = tempfile.mkdtemp(prefix="q6_revenue_cuda_")
    cu_path = os.path.join(tmpdir, "q6_revenue_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)

    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q6_revenue_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension for this process."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core(
    l_ship_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    start_day: int,
    end_day: int,
    discount_low: float,
    discount_high: float,
    quantity_limit: float,
) -> torch.Tensor:
    """Run the GPU tensor hot path.

    This calls one hand-written CUDA kernel that fuses predicate evaluation,
    projection, and reduction. The kernel scans ship dates first, then loads
    discount/quantity/price conditionally, reducing HBM traffic for the
    low-selectivity Q6 predicate. Each CUDA block performs a shared-memory
    reduction and emits one global double atomic add.
    """
    revenue = _get_ext().q6_revenue_launcher(
        l_ship_day,
        l_extendedprice,
        l_discount,
        l_quantity,
        int(start_day),
        int(end_day),
        float(discount_low),
        float(discount_high),
        float(quantity_limit),
    )
    return torch.tensor(revenue, dtype=torch.float64, device=l_extendedprice.device)


def _process_partition(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    discount_low: float,
    discount_high: float,
    quantity_limit: float,
) -> float:
    """Process one eager cuDF partition on a dask worker.

    Partition cuDF work converts the datetime column to int32 epoch days and
    exposes the needed columns as zero-copy CUDA tensors. The fused CUDA core
    then performs filter/project/aggregate in one pass; only the scalar partial
    revenue is copied back for the final small dask reduction.
    """
    l_ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    result = _query_core(
        torch.as_tensor(l_ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
        discount_low,
        discount_high,
        quantity_limit,
    )
    return float(result.item())


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    discount_low: float = 0.05,
    discount_high: float = 0.07,
    quantity_limit: float = 24.0,
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice * l_discount) AS revenue
        FROM
            lineitem
        WHERE
            l_shipdate >= CAST('1994-01-01' AS date)
            AND l_shipdate < CAST('1995-01-01' AS date)
            AND l_discount BETWEEN 0.05 AND 0.07
            AND l_quantity < 24;

    Description:
        dask-cuDF orchestrates a column-pruned scan of lineitem and invokes a
        top-level partition function on each eager cuDF partition. The partition
        function normalizes l_shipdate to int32 epoch days, converts the four
        required columns to CUDA tensors, and calls a hand-written fused CUDA
        kernel. The CUDA hot path evaluates all predicates, conditionally loads
        later columns, computes l_extendedprice * l_discount, and reduces to one
        float64 partial per partition using shared-memory block reductions plus
        one global atomic per block. dask then sums the small scalar partials.
        This avoids Torch boolean-mask temporaries and multiple tensor passes.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): input table mapping containing
            the lazy dask-cuDF lineitem table.
        start_date (str): inclusive lower bound for l_shipdate.
        end_date (str): exclusive upper bound for l_shipdate.
        discount_low (float): inclusive lower bound for l_discount.
        discount_high (float): inclusive upper bound for l_discount.
        quantity_limit (float): exclusive upper bound for l_quantity.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    df_lineitem = tables["lineitem"][
        ["l_shipdate", "l_extendedprice", "l_discount", "l_quantity"]
    ]

    partials = df_lineitem.map_partitions(
        _process_partition,
        start_day,
        end_day,
        discount_low,
        discount_high,
        quantity_limit,
        meta=float,
    )

    return float(partials.sum().compute())
