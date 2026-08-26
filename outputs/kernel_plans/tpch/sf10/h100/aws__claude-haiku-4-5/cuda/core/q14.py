import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>

#define BLOCK_SIZE 1024

__global__ void promo_revenue_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const bool* __restrict__ promo_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ total_revenue_ptr,
    double* __restrict__ promo_revenue_ptr,
    int64_t n_elements
) {
    __shared__ double block_total[BLOCK_SIZE];
    __shared__ double block_promo[BLOCK_SIZE];
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_total = 0.0;
    double my_promo = 0.0;
    
    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd >= date_lo && sd < date_hi) {
            double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
            my_total = rev;
            if (promo_ptr[idx]) {
                my_promo = rev;
            }
        }
    }
    
    block_total[threadIdx.x] = my_total;
    block_promo[threadIdx.x] = my_promo;
    __syncthreads();
    
    // Reduce total revenue
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_total[threadIdx.x] += block_total[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    // Reduce promo revenue
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_promo[threadIdx.x] += block_promo[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(total_revenue_ptr, block_total[0]);
        atomicAdd(promo_revenue_ptr, block_promo[0]);
    }
}

void promo_revenue_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor promo_flag,
    int32_t date_lo,
    int32_t date_hi,
    torch::Tensor out_total,
    torch::Tensor out_promo
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64);
    TORCH_CHECK(price.is_cuda());
    TORCH_CHECK(discount.is_cuda());
    TORCH_CHECK(shipdate_days.is_cuda());
    TORCH_CHECK(promo_flag.is_cuda());
    
    price = price.contiguous();
    discount = discount.contiguous();
    shipdate_days = shipdate_days.contiguous();
    promo_flag = promo_flag.contiguous();
    
    int64_t n = price.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    promo_revenue_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        promo_flag.data_ptr<bool>(),
        date_lo, date_hi,
        out_total.data_ptr<double>(),
        out_promo.data_ptr<double>(),
        n
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("promo_revenue_launcher", &promo_revenue_launcher, "TPC-H Q14 promo revenue (CUDA)");
}
'''

def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q14_cuda_")
    cu_path = os.path.join(tmpdir, "_q14_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q14_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

_EXT = _load_cuda()

def _launch_promo_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Launch CUDA kernel for fused filter + projection + dual aggregation.
    
    Returns: 100.0 * promo_revenue / total_revenue
    
    The kernel processes all rows in a single pass:
    - Filter by shipdate range (coalesced reads, early exit if out of range)
    - Compute revenue = price * (1 - discount) for kept rows
    - Accumulate total revenue and conditional promo revenue
    - Block-level shared-memory reduction to minimize global atomics
    - Each block atomicAdds once to global accumulators
    """
    out_total = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    out_promo = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    
    _EXT.promo_revenue_launcher(
        l_extendedprice, l_discount, l_shipdate_days, p_type_is_promo,
        shipdate_lo_days, shipdate_hi_days,
        out_total, out_promo,
    )
    
    total_val = out_total.item()
    promo_val = out_promo.item()
    
    if total_val == 0.0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_extendedprice.device)
    
    result = 100.0 * promo_val / total_val
    return torch.tensor(result, dtype=torch.float64, device=l_extendedprice.device)

def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Compute promo revenue percentage for a date range.
    
    Hot path: CUDA kernel fuses filter → project → dual aggregation:
    - Single pass through lineitem data (memory-bound scan)
    - Block-level reduction in shared memory (few atomics)
    - Coalesced reads for price, discount, shipdate, promo flag
    - Conditional revenue computation in registers
    
    Faster than reference by:
    1. One fused kernel instead of multiple eager tensor operations
    2. Shared-memory block reduction (vs. per-thread global atomics)
    3. Coalesced memory access with early predicate evaluation
    """
    return _launch_promo_revenue(
        l_extendedprice, l_discount, l_shipdate_days, p_type_is_promo,
        shipdate_lo_days, shipdate_hi_days,
    )

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL: SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue FROM lineitem, part WHERE l_partkey = p_partkey AND l_shipdate >= date '1995-09-01' AND l_shipdate < CAST('1995-10-01' AS date);
    Description: Computes the percentage of revenue from promotional parts shipped in a given month.
    Params:
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Precompute promo flag on part side before join
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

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
