import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

// Fused filter + project + block-reduce + one atomicAdd per block.
// Memory-bound scan: 4 columns × ~60M rows × 8 bytes each ≈ 1.9 GB read.
// H100 HBM3 bandwidth: 3.35 TB/s → theoretical ~0.57 ms; goal: approach that bound.
// Strategy:
//   - 1 kernel: coalesced loads, predicates in registers, conditional multiply,
//     shared-memory tree reduction, single atomicAdd per block.
//   - BLOCK_SIZE=1024 → 1024/32=32 warps per block → good SM occupancy on H100.
//   - double precision throughout for TPC-H correctness.

#define BLOCK_SIZE 1024

__global__ void q6_revenue_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const double* __restrict__ quantity_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int32_t  date_lo,
    const int32_t  date_hi,
    const double   disc_lo,
    const double   disc_hi,
    const double   qty_hi,
    double* __restrict__ out_ptr,
    const int64_t  n
) {
    __shared__ double shmem[BLOCK_SIZE];

    int64_t idx = (int64_t)blockIdx.x * BLOCK_SIZE + threadIdx.x;
    double my_rev = 0.0;

    if (idx < n) {
        int32_t sd   = shipdate_ptr[idx];
        double  disc = discount_ptr[idx];
        double  qty  = quantity_ptr[idx];
        bool keep = (sd >= date_lo) & (sd < date_hi)
                  & (disc >= disc_lo) & (disc <= disc_hi)
                  & (qty < qty_hi);
        if (keep) {
            my_rev = price_ptr[idx] * disc;
        }
    }

    shmem[threadIdx.x] = my_rev;
    __syncthreads();

    // Tree reduction in shared memory
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            shmem[threadIdx.x] += shmem[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        atomicAdd(out_ptr, shmem[0]);
}

double q6_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor quantity,
    torch::Tensor shipdate_days,
    int32_t date_lo,
    int32_t date_hi,
    double  disc_lo,
    double  disc_hi,
    double  qty_hi
) {
    TORCH_CHECK(price.scalar_type()    == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");

    // Ensure CUDA + contiguous
    if (!price.is_cuda())         price         = price.cuda();
    if (!discount.is_cuda())      discount      = discount.cuda();
    if (!quantity.is_cuda())      quantity      = quantity.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();

    price         = price.contiguous();
    discount      = discount.contiguous();
    quantity      = quantity.contiguous();
    shipdate_days = shipdate_days.contiguous();

    int64_t n = price.numel();

    // Output accumulator initialised to zero on GPU
    auto out = torch::zeros({1}, torch::TensorOptions()
                                     .dtype(torch::kFloat64)
                                     .device(price.device()));

    int64_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    q6_revenue_kernel<<<(int)blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        quantity.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        date_lo, date_hi,
        disc_lo, disc_hi, qty_hi,
        out.data_ptr<double>(),
        n
    );

    // Synchronise and return scalar
    cudaDeviceSynchronize();
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q6_launcher", &q6_launcher,
          "TPC-H Q6 fused filter+project+reduce (CUDA, float64, H100 sm_90)");
}
'''


def _load_cuda():
    """Compile and load the CUDA extension once at import time."""
    tmpdir = tempfile.mkdtemp(prefix="q6_cuda_")
    cu_path = os.path.join(tmpdir, "_q6_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q6_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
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
    SQL:
        SELECT sum(l_extendedprice * l_discount) AS revenue
        FROM   lineitem
        WHERE  l_shipdate >= CAST('1994-01-01' AS date)
          AND  l_shipdate <  CAST('1995-01-01' AS date)
          AND  l_discount BETWEEN 0.05 AND 0.07
          AND  l_quantity < 24;

    Description:
        Computes the forecast revenue increase from eliminating discounts within
        the specified range for the given year (TPC-H Q6).

        Hot path runs entirely on the GPU via a single fused CUDA kernel:
          1. cuDF columns are zero-copy-converted to CuPy → PyTorch GPU tensors
             (no host transfer).
          2. One CUDA kernel performs coalesced reads of 4 columns, evaluates all
             five predicates in registers, conditionally multiplies
             extendedprice × discount, accumulates via shared-memory tree
             reduction, and issues one atomicAdd per thread-block to a global
             accumulator — minimising HBM traffic and atomic contention.
          3. The result is returned as a Python float.

        This is faster than the eager reference because:
          - All five predicates + the multiply + the reduction are fused into a
            single GPU pass (one HBM read of ~1.9 GB vs. multiple eager passes).
          - Block-level shared-memory reduction + one atomicAdd per block avoids
            per-thread global atomics.

    Params:
        tables       : dict with key "lineitem" as a cudf.DataFrame.
        shipdate_lo  : inclusive lower bound ship date (default "1994-01-01").
        shipdate_hi  : exclusive upper bound ship date (default "1995-01-01").
        discount_lo  : inclusive lower bound discount  (default 0.05).
        discount_hi  : inclusive upper bound discount  (default 0.07).
        quantity_hi  : exclusive upper bound quantity  (default 24.0).

    Returns:
        float: summed revenue (l_extendedprice * l_discount for qualifying rows).
    """
    df_lineitem = tables["lineitem"]

    # Convert date strings to int32 epoch-days (matches reference convention)
    shipdate_lo_days: int = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days: int = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Zero-copy: cuDF series → CuPy array → CUDA torch.Tensor (stays on GPU)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )  # int32
    l_discount_t = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(), dtype=torch.float64
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    )
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )

    rev: float = _EXT.q6_launcher(
        l_extendedprice_t,
        l_discount_t,
        l_quantity_t,
        l_shipdate_days_t,
        shipdate_lo_days,
        shipdate_hi_days,
        float(discount_lo),
        float(discount_hi),
        float(quantity_hi),
    )
    return float(rev)
