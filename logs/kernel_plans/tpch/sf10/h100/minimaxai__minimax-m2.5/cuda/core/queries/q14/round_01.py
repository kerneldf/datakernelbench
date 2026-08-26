import os
import tempfile
import torch
from torch.utils.cpp_extension import load
import cudf
import pandas as pd


# ----------------------------------------------------------------------
# CUDA kernel source: fused filter → project → aggregate for Q6 promo
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// Fused kernel: filter by ship date, compute revenue, aggregate total & promo sums
__global__ void promo_revenue_kernel(
    const double* __restrict__ price,
    const double* __restrict__ discount,
    const int32_t* __restrict__ shipdate,
    const uint8_t* __restrict__ promo,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ total_out,
    double* __restrict__ promo_out,
    int64_t n)
{
    __shared__ double block_total[BLOCK_SIZE];
    __shared__ double block_promo[BLOCK_SIZE];

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    double my_total = 0.0;
    double my_promo = 0.0;

    if (idx < n) {
        int32_t sd = shipdate[idx];
        if (sd >= date_lo && sd < date_hi) {
            double rev = price[idx] * (1.0 - discount[idx]);
            my_total = rev;
            if (promo[idx] != 0) my_promo = rev;
        }
    }

    block_total[threadIdx.x] = my_total;
    block_promo[threadIdx.x] = my_promo;
    __syncthreads();

    // Block-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_total[threadIdx.x] += block_total[threadIdx.x + s];
            block_promo[threadIdx.x] += block_promo[threadIdx.x + s];
        }
        __syncthreads();
    }

    // One atomic add per block
    if (threadIdx.x == 0) {
        atomicAdd(total_out, block_total[0]);
        atomicAdd(promo_out, block_promo[0]);
    }
}

// Launcher that accepts torch::Tensor arguments, moves them to GPU,
// runs the kernel, and returns {total_revenue, promo_revenue}
std::vector<double> promo_revenue_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate,
    torch::Tensor promo,   // expected to be uint8_t
    int32_t date_lo,
    int32_t date_hi)
{
    TORCH_CHECK(price.is_cuda(), "price must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(shipdate.is_cuda(), "shipdate must be a CUDA tensor");
    TORCH_CHECK(promo.is_cuda(), "promo must be a CUDA tensor");

    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(shipdate.scalar_type() == torch::kInt32, "shipdate must be int32");
    TORCH_CHECK(promo.scalar_type() == torch::kUInt8, "promo must be uint8");

    // Ensure contiguous memory layout
    price = price.contiguous();
    discount = discount.contiguous();
    shipdate = shipdate.contiguous();
    promo = promo.contiguous();

    // Allocate output tensors on the same device
    auto total_out = torch::zeros({1}, price.options()).to(price.device());
    auto promo_out = torch::zeros({1}, price.options()).to(price.device());

    int64_t n = price.numel();
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    promo_revenue_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate.data_ptr<int32_t>(),
        promo.data_ptr<uint8_t>(),
        date_lo,
        date_hi,
        total_out.data_ptr<double>(),
        promo_out.data_ptr<double>(),
        n);

    cudaDeviceSynchronize();  // Ensure kernel completion before reading results

    double total = total_out.item<double>();
    double promo_val = promo_out.item<double>();
    return {total, promo_val};
}

// PyBind binding
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("promo_revenue", &promo_revenue_launcher,
          "Fused CUDA kernel for TPC-H Q6 promo revenue computation");
}
'''


def _load_cuda():
    """Write the CUDA source to a temporary file and JIT‑compile the extension."""
    tmpdir = tempfile.mkdtemp(prefix="q06_cuda_")
    cu_path = os.path.join(tmpdir, "kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    ext = load(
        name="q06_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )
    return ext


# Compile the CUDA extension once at import time
_EXT = _load_cuda()


def _launch_promo_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Moves input tensors to GPU (if needed), converts promo flag to uint8,
    invokes the fused CUDA kernel and returns (total_revenue, promo_revenue)
    as float64 tensors on the same device.
    """
    # Ensure tensors are on CUDA
    if not l_extendedprice.is_cuda():
        l_extendedprice = l_extendedprice.cuda()
    if not l_discount.is_cuda():
        l_discount = l_discount.cuda()
    if not l_shipdate_days.is_cuda():
        l_shipdate_days = l_shipdate_days.cuda()
    # Convert bool promo flag to uint8 and move to GPU
    promo_u8 = p_type_is_promo.to(torch.uint8)
    if not promo_u8.is_cuda():
        promo_u8 = promo_u8.cuda()

    # Call the compiled CUDA launcher
    total_val, promo_val = _EXT.promo_revenue(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        promo_u8,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # Wrap results in tensors on the appropriate device
    device = l_extendedprice.device
    total_t = torch.tensor(total_val, dtype=torch.float64, device=device)
    promo_t = torch.tensor(promo_val, dtype=torch.float64, device=device)
    return total_t, promo_t


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Core compute on GPU: fused filter → project → aggregate.
    Uses a hand‑written CUDA kernel to evaluate the date filter,
    compute revenue = l_extendedprice * (1 - l_discount), and
    accumulate total and promotional revenue in a single pass.
    Returns the percentage 100 * promo / total.
    """
    total_t, promo_t = _launch_promo_revenue(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    # Guard against division by zero (empty result)
    if total_t.item() == 0.0:
        return torch.tensor(0.0, dtype=torch.float64, device=l_extendedprice.device)
    ratio = 100.0 * promo_t / total_t
    return ratio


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

    # Pre‑compute promo flag on part side before join
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    # Convert columns to tensors (CPU → will be moved to GPU inside _query_core)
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
