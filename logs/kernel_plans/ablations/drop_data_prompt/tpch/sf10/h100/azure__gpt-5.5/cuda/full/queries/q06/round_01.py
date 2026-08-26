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
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#define BLOCK_SIZE 1024
#define WARP_SIZE 32

__inline__ __device__ double warp_reduce_sum(double val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void q6_revenue_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ quantity_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double warp_sums[BLOCK_SIZE / WARP_SIZE];

    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;

    double thread_sum = 0.0;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);

    for (
        int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + tid;
        idx < n_elements;
        idx += stride
    ) {
        const int32_t sd = shipdate_ptr[idx];

        // Staged predicate evaluation: load the wider FP64 columns only after
        // cheaper / more selective predicates pass. This reduces HBM traffic for
        // TPC-H Q6, which is a memory-bound filtered scan.
        if ((sd >= date_lo) && (sd < date_hi)) {
            const double disc = discount_ptr[idx];
            if ((disc >= disc_lo) && (disc <= disc_hi)) {
                const double qty = quantity_ptr[idx];
                if (qty < qty_hi) {
                    thread_sum += price_ptr[idx] * disc;
                }
            }
        }
    }

    double sum = warp_reduce_sum(thread_sum);

    if (lane == 0) {
        warp_sums[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        double block_sum = warp_sums[lane];
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            atomicAdd(out_ptr, block_sum);
        }
    }
}

double q6_revenue_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor quantity,
    torch::Tensor shipdate_days,
    int32_t date_lo,
    int32_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi
) {
    TORCH_CHECK(price.is_cuda(), "l_extendedprice must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "l_discount must be a CUDA tensor");
    TORCH_CHECK(quantity.is_cuda(), "l_quantity must be a CUDA tensor");
    TORCH_CHECK(shipdate_days.is_cuda(), "l_shipdate_days must be a CUDA tensor");

    TORCH_CHECK(price.scalar_type() == at::kDouble, "l_extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == at::kDouble, "l_discount must be float64");
    TORCH_CHECK(quantity.scalar_type() == at::kDouble, "l_quantity must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == at::kInt, "l_shipdate_days must be int32");

    TORCH_CHECK(discount.numel() == price.numel(), "discount length mismatch");
    TORCH_CHECK(quantity.numel() == price.numel(), "quantity length mismatch");
    TORCH_CHECK(shipdate_days.numel() == price.numel(), "shipdate length mismatch");

    const int device_index = price.get_device();
    TORCH_CHECK(discount.get_device() == device_index, "discount device mismatch");
    TORCH_CHECK(quantity.get_device() == device_index, "quantity device mismatch");
    TORCH_CHECK(shipdate_days.get_device() == device_index, "shipdate device mismatch");

    c10::cuda::CUDAGuard device_guard(price.device());

    price = price.contiguous();
    discount = discount.contiguous();
    quantity = quantity.contiguous();
    shipdate_days = shipdate_days.contiguous();

    const int64_t n = price.numel();
    if (n == 0) {
        return 0.0;
    }

    auto out = torch::zeros({1}, price.options());

    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    cudaDeviceProp prop;
    cudaError_t prop_err = cudaGetDeviceProperties(&prop, device_index);
    TORCH_CHECK(prop_err == cudaSuccess, "cudaGetDeviceProperties failed: ", cudaGetErrorString(prop_err));

    // Grid-stride scan: enough blocks to fill H100 SMs while avoiding one
    // global atomic per 1024 input rows on very large lineitem tables.
    const int max_blocks = std::max(1, prop.multiProcessorCount * 8);
    blocks = std::min(blocks, max_blocks);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);

    q6_revenue_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        quantity.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        date_lo,
        date_hi,
        disc_lo,
        disc_hi,
        qty_hi,
        out.data_ptr<double>(),
        n
    );

    cudaError_t launch_err = cudaGetLastError();
    TORCH_CHECK(launch_err == cudaSuccess, "q6_revenue_kernel launch failed: ", cudaGetErrorString(launch_err));

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q6_revenue_launcher", &q6_revenue_launcher, "TPC-H Q6 fused filter-project-aggregate revenue CUDA launcher");
}
'''


def _load_cuda() -> Any:
    """
    Compile and load the CUDA extension.

    The CUDA/C++ source is written to a temporary on-disk .cu file and JIT-built
    with torch.utils.cpp_extension.load. The hot path itself runs in the fused
    CUDA kernel, not in PyTorch eager operations.
    """
    tmpdir = tempfile.mkdtemp(prefix="q6_cuda_h100_")
    cu_path = os.path.join(tmpdir, "_q6_revenue_kernel.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)

    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q6_cuda_ext_h100_v1",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT: Any = _load_cuda()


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
    Run the TPC-H Q6 tensor hot path in one fused CUDA kernel.

    The kernel performs filter, projection, and global sum in a single coalesced
    GPU scan. It uses staged conditional loads, per-thread accumulation,
    warp/block reduction, and one global atomic add per block, avoiding PyTorch
    mask materialization and multiple temporary tensors.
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
        Computes TPC-H Q6 revenue. cuDF is used only for column access and for
        converting l_shipdate to int32 epoch days, matching the reference date
        semantics. The bulk filter/project/aggregate runs in one fused CUDA
        kernel on GPU memory. This is faster for the memory-bound scan because
        it avoids PyTorch boolean-mask temporaries, avoids multiple passes over
        wide FP64 columns, conditionally loads expensive columns after selective
        predicates pass, and reduces with one atomicAdd per CUDA block.

    Params:
        tables (dict[str, cudf.DataFrame]): Input tables; requires
            tables["lineitem"] with l_shipdate, l_discount, l_quantity, and
            l_extendedprice columns.
        shipdate_lo (str): Inclusive lower bound ship date.
        shipdate_hi (str): Exclusive upper bound ship date.
        discount_lo (float): Inclusive lower bound discount.
        discount_hi (float): Inclusive upper bound discount.
        quantity_hi (float): Exclusive upper bound quantity.

    Returns:
        float: Revenue sum as a Python float.
    """
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    revenue = _EXT.q6_revenue_launcher(
        l_extendedprice_t,
        l_discount_t,
        l_quantity_t,
        l_shipdate_days_t,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        float(discount_lo),
        float(discount_hi),
        float(quantity_hi),
    )
    return float(revenue)
