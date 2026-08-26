import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_fp16.h>

#define BLOCK_SIZE 1024

__global__ void q14_kernel(
    const int32_t* __restrict__ shipdate_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const uint8_t* __restrict__ promo_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_total,
    double* __restrict__ out_promo,
    int64_t n_elements
) {
    __shared__ double s_total[BLOCK_SIZE];
    __shared__ double s_promo[BLOCK_SIZE];

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_total = 0.0;
    double my_promo = 0.0;

    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        // Date filter
        if (sd >= date_lo && sd < date_hi) {
            // Revenue projection
            double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
            my_total = rev;
            // Conditional promo accumulation
            if (promo_ptr[idx]) {
                my_promo = rev;
            }
        }
    }

    s_total[threadIdx.x] = my_total;
    s_promo[threadIdx.x] = my_promo;
    __syncthreads();

    // Block reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_total[threadIdx.x] += s_total[threadIdx.x + s];
            s_promo[threadIdx.x] += s_promo[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Global atomic update (one per block)
    if (threadIdx.x == 0) {
        atomicAdd(out_total, s_total[0]);
        atomicAdd(out_promo, s_promo[0]);
    }
}

torch::Tensor q14_launcher(
    torch::Tensor shipdate_days,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor is_promo,
    int32_t date_lo,
    int32_t date_hi
) {
    // Ensure inputs are on CUDA and contiguous
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    if (!extendedprice.is_cuda()) extendedprice = extendedprice.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!is_promo.is_cuda()) is_promo = is_promo.cuda();

    shipdate_days = shipdate_days.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    is_promo = is_promo.contiguous();

    // Dtype validation
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(is_promo.scalar_type() == torch::kUInt8, "is_promo must be uint8");

    int64_t n = extendedprice.numel();
    // Output tensor: [total_revenue, promo_revenue]
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    auto out = torch::zeros({2}, options);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    q14_kernel<<<blocks, BLOCK_SIZE>>>(
        shipdate_days.data_ptr<int32_t>(),
        extendedprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        is_promo.data_ptr<uint8_t>(),
        date_lo,
        date_hi,
        out.data_ptr<double>(),
        out.data_ptr<double>() + 1,
        n
    );

    // Check for launch errors
    // C10_CUDA_KERNEL_LAUNCH_CHECK(); // Optional, PyTorch usually handles sync on access
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher, "TPC-H Q14 Fused Revenue Aggregation");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q14_cuda_")
    cu_path = os.path.join(tmpdir, "_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    
    # H100 uses sm_90
    return load(
        name="q14_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Executes the fused CUDA kernel for filter, project, and aggregate.
    Runs on GPU: filter (date), project (revenue), aggregate (sum total, sum promo).
    Returns the promo revenue percentage as a scalar torch.Tensor.
    """
    # Ensure promo mask is uint8 for CUDA kernel compatibility
    if p_type_is_promo.dtype == torch.bool:
        p_type_is_promo = p_type_is_promo.to(torch.uint8)
    
    # Launcher returns tensor of shape (2,): [total_revenue, promo_revenue]
    sums = _EXT.q14_launcher(
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days
    )
    
    total = sums[0].item()
    promo = sums[1].item()
    
    if total == 0.0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_extendedprice.device)
    
    res = 100.0 * promo / total
    return torch.tensor(res, dtype=torch.float64, device=l_extendedprice.device)

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL: SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue FROM lineitem, part WHERE l_partkey = p_partkey AND l_shipdate >= date '1995-09-01' AND l_shipdate < CAST('1995-10-01' AS date);
    Description: Computes the percentage of revenue from promotional parts shipped in a given month. 
                 Uses cuDF for join and string filtering (p_type), then transfers compacted columns to GPU.
                 A fused CUDA kernel performs the date filter, revenue projection, and dual aggregation 
                 (total vs promo) in a single pass over HBM, minimizing kernel launch overhead and memory traffic.
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables ('lineitem', 'part').
        shipdate_lo (str): Inclusive lower bound on l_shipdate (YYYY-MM-DD).
        shipdate_hi (str): Exclusive upper bound on l_shipdate (YYYY-MM-DD).
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Precompute promo flag on part side before join (string op in cuDF)
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    # Join in cuDF (optimized for FK join)
    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    # Prepare tensors for CUDA kernel
    # l_shipdate is datetime64[s], convert to int32 epoch days
    l_shipdate_days_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_type_is_promo_t = torch.as_tensor(joined["p_type_is_promo"].astype("bool").to_cupy())

    res = _query_core(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return float(res.item())
