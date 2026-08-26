import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load as _cpp_load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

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
    price         = price.contiguous();
    discount      = discount.contiguous();
    quantity      = quantity.contiguous();
    shipdate_days = shipdate_days.contiguous();

    int64_t n = price.numel();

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

    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q6_launcher", &q6_launcher,
          "TPC-H Q6 fused filter+project+reduce (CUDA, float64, H100 sm_90)");
}
'''

# Write and compile once at module import
_tmpdir = tempfile.mkdtemp(prefix="q6_cuda_")
_cu_path = os.path.join(_tmpdir, "_q6_kernels.cu")
_build_dir = os.path.join(_tmpdir, "build")
os.makedirs(_build_dir, exist_ok=True)
with open(_cu_path, "w") as _f:
    _f.write(_CUDA_SOURCE)

_EXT = _cpp_load(
    name="q6_cuda_ext",
    sources=[_cu_path],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
    with_cuda=True,
    build_directory=_build_dir,
    verbose=False,
)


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
        TPC-H Q6 revenue forecast. Hot path: single fused CUDA kernel over
        ~60M lineitem rows. cuDF columns are zero-copy converted to CUDA
        torch tensors; one GPU kernel does coalesced reads, all five
        predicates in registers, conditional multiply, shared-memory block
        reduction, one atomicAdd per block. No cudaDeviceSynchronize in the
        launcher — torch.Tensor.item() on the output tensor provides the
        implicit sync, avoiding extra overhead.

    Params:
        tables      : dict with "lineitem" cudf.DataFrame.
        shipdate_lo : inclusive lower bound date string.
        shipdate_hi : exclusive upper bound date string.
        discount_lo : inclusive lower bound discount.
        discount_hi : inclusive upper bound discount.
        quantity_hi : exclusive upper bound quantity.

    Returns:
        float: sum(l_extendedprice * l_discount) for qualifying rows.
    """
    df_lineitem = tables["lineitem"]

    shipdate_lo_days: int = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days: int = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Zero-copy: cuDF -> CuPy -> CUDA torch.Tensor (all stays on GPU)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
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
