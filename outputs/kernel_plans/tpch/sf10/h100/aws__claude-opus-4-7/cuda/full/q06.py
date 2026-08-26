import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 512
#define ITEMS_PER_THREAD 8

__global__ void q6_kernel(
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
    __shared__ double sdata[BLOCK_SIZE];

    int64_t tid = threadIdx.x;
    int64_t base = (int64_t)blockIdx.x * BLOCK_SIZE * ITEMS_PER_THREAD + tid;
    double my_rev = 0.0;

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        int64_t idx = base + (int64_t)i * BLOCK_SIZE;
        if (idx < n_elements) {
            int32_t sd = shipdate_ptr[idx];
            if (sd >= date_lo && sd < date_hi) {
                double disc = discount_ptr[idx];
                if (disc >= disc_lo && disc <= disc_hi) {
                    double qty = quantity_ptr[idx];
                    if (qty < qty_hi) {
                        double price = price_ptr[idx];
                        my_rev += price * disc;
                    }
                }
            }
        }
    }

    sdata[tid] = my_rev;
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid < 32) {
        volatile double* vsd = sdata;
        double v = vsd[tid] + vsd[tid + 32];
        vsd[tid] = v;
        v += vsd[tid + 16]; vsd[tid] = v;
        v += vsd[tid + 8];  vsd[tid] = v;
        v += vsd[tid + 4];  vsd[tid] = v;
        v += vsd[tid + 2];  vsd[tid] = v;
        v += vsd[tid + 1];  vsd[tid] = v;
    }
    if (tid == 0) atomicAdd(out_ptr, sdata[0]);
}

double q6_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor quantity,
    torch::Tensor shipdate_days,
    int64_t date_lo,
    int64_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate must be int32");

    price = price.contiguous();
    discount = discount.contiguous();
    quantity = quantity.contiguous();
    shipdate_days = shipdate_days.contiguous();

    int64_t n = price.numel();
    auto out = torch::zeros({1}, price.options());

    int64_t per_block = (int64_t)BLOCK_SIZE * ITEMS_PER_THREAD;
    int64_t blocks = (n + per_block - 1) / per_block;

    q6_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        quantity.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        (int32_t)date_lo, (int32_t)date_hi,
        disc_lo, disc_hi, qty_hi,
        out.data_ptr<double>(), n
    );
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q6_launcher", &q6_launcher, "TPC-H Q6 fused filter+aggregate (CUDA)");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q6_cuda_")
    cu_path = os.path.join(tmpdir, "_q6_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q6_cuda_ext_full",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
    discount_lo: float = 0.05,
    discount_hi: float = 0.07,
    quantity_hi: float = 24.0,
) -> float:
    """
    SQL: SELECT sum(l_extendedprice * l_discount) AS revenue FROM lineitem
         WHERE l_shipdate >= CAST('1994-01-01' AS date) AND l_shipdate < CAST('1995-01-01' AS date)
         AND l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24;

    Description:
        cuDF prepares zero-copy column tensors (int32 epoch days for l_shipdate; fp64 for
        l_discount, l_quantity, l_extendedprice). A single fused CUDA kernel performs the
        filter, projection (price * discount) and global sum in one pass over HBM with:
          * 8 items/thread coalesced loads (more work per launch, better ILP)
          * shipdate-first short-circuit (most rows fail the year window) so price/qty are
            only loaded when needed (fewer HBM bytes for skipped rows)
          * shared-memory tree reduction with warp-shuffle-style tail
          * one atomicAdd per block on the global accumulator
        This collapses the reference's many eager kernels (mask, gather, multiply, sum)
        into a single memory-bound pass — the ideal shape for an H100 column scan.

    Params:
        shipdate_lo (str): inclusive lower bound ship date.
        shipdate_hi (str): exclusive upper bound ship date.
        discount_lo (float): inclusive lower bound discount.
        discount_hi (float): inclusive upper bound discount.
        quantity_hi (float): exclusive upper bound quantity.
    """
    df = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    shipdate_days_t = torch.as_tensor(
        ((df["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    discount_t = torch.as_tensor(df["l_discount"].to_cupy(), dtype=torch.float64)
    quantity_t = torch.as_tensor(df["l_quantity"].to_cupy(), dtype=torch.float64)
    price_t = torch.as_tensor(df["l_extendedprice"].to_cupy(), dtype=torch.float64)

    rev = _EXT.q6_launcher(
        price_t,
        discount_t,
        quantity_t,
        shipdate_days_t,
        shipdate_lo_days,
        shipdate_hi_days,
        float(discount_lo),
        float(discount_hi),
        float(quantity_hi),
    )
    return float(rev)
