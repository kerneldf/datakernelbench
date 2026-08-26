import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 1024
#define WARPS_PER_BLOCK 32
#define WARP_SIZE 32

__device__ __forceinline__ double warp_reduce(double val) {
    unsigned int lane = threadIdx.x % WARP_SIZE;
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, i);
    }
    return val;
}

__global__ void q6_kernel(
    const double* __restrict__ price,
    const double* __restrict__ discount,
    const double* __restrict__ quantity,
    const int32_t* __restrict__ shipdate,
    int32_t date_lo,
    int32_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi,
    double* __restrict__ out,
    int64_t n
) {
    __shared__ double warp_sums[WARPS_PER_BLOCK];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    
    double val = 0.0;
    if (idx < n) {
        int32_t sd = shipdate[idx];
        double d = discount[idx];
        double q = quantity[idx];
        
        if (sd >= date_lo && sd < date_hi && d >= disc_lo && d <= disc_hi && q < qty_hi) {
            val = price[idx] * d;
        }
    }
    
    // Warp-level reduction
    double warp_val = warp_reduce(val);
    
    // First thread of each warp writes to shared memory
    if (lane_id == 0) {
        warp_sums[warp_id] = warp_val;
    }
    __syncthreads();
    
    // Final reduction by first warp
    double block_val = 0.0;
    if (warp_id == 0) {
        block_val = (lane_id < WARPS_PER_BLOCK) ? warp_sums[lane_id] : 0.0;
        block_val = warp_reduce(block_val);
        if (lane_id == 0) {
            atomicAdd(out, block_val);
        }
    }
}

double q6_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor quantity,
    torch::Tensor shipdate,
    int32_t date_lo,
    int32_t date_hi,
    double disc_lo,
    double disc_hi,
    double qty_hi
) {
    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!quantity.is_cuda()) quantity = quantity.cuda();
    if (!shipdate.is_cuda()) shipdate = shipdate.cuda();
    
    price = price.contiguous();
    discount = discount.contiguous();
    quantity = quantity.contiguous();
    shipdate = shipdate.contiguous();
    
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(quantity.scalar_type() == torch::kFloat64, "quantity must be float64");
    TORCH_CHECK(shipdate.scalar_type() == torch::kInt32, "shipdate must be int32");

    int64_t n = price.numel();
    torch::Tensor out = torch::zeros({1}, price.options());
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q6_kernel<<<blocks, BLOCK_SIZE, 0, 0>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        quantity.data_ptr<double>(),
        shipdate.data_ptr<int32_t>(),
        date_lo, date_hi, disc_lo, disc_hi, qty_hi,
        out.data_ptr<double>(),
        n
    );
    
    return out.item<double>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q6_launcher", &q6_launcher, "TPC-H Q6 CUDA Kernel");
}
'''

# Use a fixed directory to avoid recompilation on repeated imports
_CUDA_CACHE_DIR = os.path.join(tempfile.gettempdir(), "q6_cuda_cache")
os.makedirs(_CUDA_CACHE_DIR, exist_ok=True)

def _load_cuda():
    cu_path = os.path.join(_CUDA_CACHE_DIR, "_q6_kernels.cu")
    build_dir = os.path.join(_CUDA_CACHE_DIR, "build")
    os.makedirs(build_dir, exist_ok=True)
    
    # Only write if file doesn't exist (cached compilation)
    if not os.path.exists(cu_path):
        with open(cu_path, "w") as f:
            f.write(_CUDA_SOURCE)
    
    return load(
        name="q6_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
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
    SQL: SELECT sum(l_extendedprice * l_discount) AS revenue FROM lineitem
         WHERE l_shipdate >= CAST('1994-01-01' AS date) AND l_shipdate < CAST('1995-01-01' AS date)
         AND l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24;
    Description: Computes the forecast revenue increase. Uses a fused CUDA kernel with warp-level
                 reduction for optimal H100 performance. Minimizes HBM bandwidth with coalesced loads,
                 conditional projection, and warp-shuffle reduction before single atomicAdd per block.
    Params:
        tables (dict[str, cudf.DataFrame]): Dictionary containing 'lineitem' DataFrame.
        shipdate_lo (str): inclusive lower bound ship date.
        shipdate_hi (str): exclusive upper bound ship date.
        discount_lo (float): inclusive lower bound discount.
        discount_hi (float): inclusive upper bound discount.
        quantity_hi (float): exclusive upper bound quantity.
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

    res = _EXT.q6_launcher(
        l_extendedprice_t,
        l_discount_t,
        l_quantity_t,
        l_shipdate_days_t,
        shipdate_lo_days,
        shipdate_hi_days,
        discount_lo,
        discount_hi,
        quantity_hi,
    )
    
    return float(res)
