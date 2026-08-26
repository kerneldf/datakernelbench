import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void q6_revenue_kernel(
    const double* __restrict__ extendedprice_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ quantity_ptr,
    const int32_t* __restrict__ shipdate_days_ptr,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    double discount_lo,
    double discount_hi,
    double quantity_hi,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double block_revenue[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                + static_cast<int64_t>(threadIdx.x);

    double my_revenue = 0.0;

    if (idx < n_elements) {
        const int32_t shipdate_days = shipdate_days_ptr[idx];
        const double discount = discount_ptr[idx];
        const double quantity = quantity_ptr[idx];

        const bool keep =
            (shipdate_days >= shipdate_lo_days) &&
            (shipdate_days < shipdate_hi_days) &&
            (discount >= discount_lo) &&
            (discount <= discount_hi) &&
            (quantity < quantity_hi);

        if (keep) {
            const double extendedprice = extendedprice_ptr[idx];
            my_revenue = extendedprice * discount;
        }
    }

    block_revenue[threadIdx.x] = my_revenue;
    __syncthreads();

    #pragma unroll
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            block_revenue[threadIdx.x] += block_revenue[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_ptr, block_revenue[0]);
    }
}

double q6_revenue_launcher(
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor quantity,
    torch::Tensor shipdate_days,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    double discount_lo,
    double discount_hi,
    double quantity_hi
) {
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(quantity.is_cuda(), "quantity must be a CUDA tensor");
    TORCH_CHECK(shipdate_days.is_cuda(), "shipdate_days must be a CUDA tensor");

    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");

    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    quantity = quantity.contiguous();
    shipdate_days = shipdate_days.contiguous();

    const int64_t n = extendedprice.numel();
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(quantity.numel() == n, "quantity length mismatch");
    TORCH_CHECK(shipdate_days.numel() == n, "shipdate_days length mismatch");

    if (n == 0) {
        return 0.0;
    }

    auto out = torch::zeros({1}, extendedprice.options());
    const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q6_revenue_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        quantity.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        shipdate_lo_days,
        shipdate_hi_days,
        discount_lo,
        discount_hi,
        quantity_hi,
        out.data_ptr<double>(),
        n
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q6_revenue_launcher", &q6_revenue_launcher, "TPC-H Q6 fused filter/project/sum CUDA launcher");
}
'''


def _load_cuda_extension() -> Any:
    """Compile the CUDA extension once at module import; device hot path lives in _CUDA_SOURCE."""
    tmpdir = tempfile.mkdtemp(prefix="tpch_q6_cuda_")
    cu_path = os.path.join(tmpdir, "q6_revenue_kernel.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)

    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="tpch_q6_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda_extension()


def _query_core(
    l_shipdate_days: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    discount_lo: float,
    discount_hi: float,
    quantity_hi: float,
) -> torch.Tensor:
    """
    Runs the TPC-H Q6 hot path in one hand-written CUDA kernel.

    The kernel performs the date/discount/quantity filter, conditionally loads
    l_extendedprice only for qualifying rows, computes l_extendedprice*l_discount
    in registers, reduces within each CUDA block using shared memory, and issues
    one double-precision atomic add per block. This avoids PyTorch's separate
    mask creation, masked gathers, multiplication temporary, and reduction pass.
    """
    revenue = _EXT.q6_revenue_launcher(
        l_extendedprice,
        l_discount,
        l_quantity,
        l_shipdate_days,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        float(discount_lo),
        float(discount_hi),
        float(quantity_hi),
    )
    return torch.tensor(revenue, dtype=torch.float64, device=l_extendedprice.device)


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
    discount_lo: float = 0.05,
    discount_hi: float = 0.07,
    quantity_hi: float = 24.0,
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice * l_discount) AS revenue
        FROM lineitem
        WHERE l_shipdate >= CAST('1994-01-01' AS date)
          AND l_shipdate < CAST('1995-01-01' AS date)
          AND l_discount BETWEEN 0.05 AND 0.07
          AND l_quantity < 24;

    Description:
        Computes TPC-H Q6 revenue. cuDF is used only for column access and for
        converting l_shipdate from datetime64[s] to int32 epoch days, matching
        the reference semantics. The bulk scan runs in a fused CUDA kernel:
        filter, projection, and aggregation are done in one coalesced pass with
        shared-memory block reductions and one global atomic add per block. This
        is faster for this memory-bound query because it avoids materializing a
        boolean mask and masked temporary columns in PyTorch.

    Params:
        tables: Mapping containing the cuDF table "lineitem".
        shipdate_lo: Inclusive lower bound ship date.
        shipdate_hi: Exclusive upper bound ship date.
        discount_lo: Inclusive lower bound discount.
        discount_hi: Inclusive upper bound discount.
        quantity_hi: Exclusive upper bound quantity.
    """
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    result = _query_core(
        l_shipdate_days_t,
        l_discount_t,
        l_quantity_t,
        l_extendedprice_t,
        shipdate_lo_days,
        shipdate_hi_days,
        discount_lo,
        discount_hi,
        quantity_hi,
    )
    return float(result.item())
