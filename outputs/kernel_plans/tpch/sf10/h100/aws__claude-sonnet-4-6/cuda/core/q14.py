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

/*
 * Fused kernel for TPC-H Q14:
 *  - Filter by shipdate range (int32 epoch days)
 *  - Compute revenue = extendedprice * (1.0 - discount)
 *  - Accumulate total_revenue and promo_revenue (where is_promo == true)
 *  - One kernel pass, block shared-mem reduce, one atomicAdd per block per accumulator
 *  Memory-bound: fuses filter + project + two aggregates into a single HBM pass.
 */
__global__ void q14_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const bool*   __restrict__ is_promo_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_total,
    double* __restrict__ out_promo,
    int64_t n_elements
) {
    __shared__ double block_total[BLOCK_SIZE];
    __shared__ double block_promo[BLOCK_SIZE];

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    double my_total = 0.0;
    double my_promo = 0.0;

    if (idx < n_elements) {
        int32_t sd = shipdate_ptr[idx];
        if (sd >= date_lo && sd < date_hi) {
            double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
            my_total = rev;
            my_promo = is_promo_ptr[idx] ? rev : 0.0;
        }
    }

    block_total[threadIdx.x] = my_total;
    block_promo[threadIdx.x] = my_promo;
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_total[threadIdx.x] += block_total[threadIdx.x + s];
            block_promo[threadIdx.x] += block_promo[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_total, block_total[0]);
        atomicAdd(out_promo, block_promo[0]);
    }
}

std::vector<double> q14_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor is_promo,
    int32_t date_lo,
    int32_t date_hi
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(is_promo.scalar_type() == torch::kBool, "is_promo must be bool");

    price       = price.contiguous();
    discount    = discount.contiguous();
    shipdate_days = shipdate_days.contiguous();
    is_promo    = is_promo.contiguous();

    TORCH_CHECK(price.is_cuda(), "price must be on CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be on CUDA");
    TORCH_CHECK(shipdate_days.is_cuda(), "shipdate_days must be on CUDA");
    TORCH_CHECK(is_promo.is_cuda(), "is_promo must be on CUDA");

    int64_t n = price.numel();
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(price.device());
    auto out_total = torch::zeros({1}, opts);
    auto out_promo = torch::zeros({1}, opts);

    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q14_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        is_promo.data_ptr<bool>(),
        date_lo,
        date_hi,
        out_total.data_ptr<double>(),
        out_promo.data_ptr<double>(),
        n
    );

    cudaDeviceSynchronize();

    std::vector<double> result = {out_total.item<double>(), out_promo.item<double>()};
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher, "TPC-H Q14 promo revenue fused kernel (CUDA)");
}
'''


def _load_cuda():
    """Compile the CUDA extension once at import time."""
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
        verbose=False,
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
    GPU hot path for TPC-H Q14.

    Runs entirely on GPU via a single fused CUDA kernel:
      1. Filter rows by shipdate range (int32 epoch days) — memory-bound predicate.
      2. Compute revenue = extendedprice * (1 - discount) in registers.
      3. Conditionally accumulate promo_revenue when is_promo is true.
      4. Block shared-memory tree reduction, one atomicAdd per block into two global fp64 accumulators.

    Why faster than reference:
      - Single HBM pass over all columns (reference: multiple passes for mask, filter, sum).
      - Block-level shared-memory reduce before global atomic (fewer atomic contentions).
      - No intermediate masked tensors allocated on device (saves HBM bandwidth).
    """
    result = _EXT.q14_launcher(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
    )
    total_rev = result[0]
    promo_rev = result[1]
    if total_rev == 0.0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_extendedprice.device)
    return torch.tensor(
        100.0 * promo_rev / total_rev,
        dtype=torch.float64,
        device=l_extendedprice.device,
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
