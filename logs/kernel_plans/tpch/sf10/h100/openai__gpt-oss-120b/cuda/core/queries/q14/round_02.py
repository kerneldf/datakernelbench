import os
import tempfile

import pandas as pd
import torch
import cudf
from torch.utils.cpp_extension import load

# ----------------------------------------------------------------------
# CUDA device code (kernel + launcher) embedded as a string.
# ----------------------------------------------------------------------
_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cstdint>

#define BLOCK_SIZE 1024

// Fused kernel: filter by shipdate, compute revenue, and accumulate total
// and promotional revenue in one pass.
__global__ void promo_kernel(
    const double* __restrict__ extprice,
    const double* __restrict__ discount,
    const int32_t* __restrict__ shipdate,
    const uint8_t* __restrict__ is_promo,
    int32_t lo_day,
    int32_t hi_day,
    double* __restrict__ out_total,
    double* __restrict__ out_promo,
    int64_t N)
{
    __shared__ double s_total[BLOCK_SIZE];
    __shared__ double s_promo[BLOCK_SIZE];

    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    double my_total = 0.0;
    double my_promo = 0.0;

    if (idx < N) {
        int32_t sd = shipdate[idx];
        if (sd >= lo_day && sd < hi_day) {
            double rev = extprice[idx] * (1.0 - discount[idx]);
            my_total = rev;
            if (is_promo[idx]) {
                my_promo = rev;
            }
        }
    }

    s_total[threadIdx.x] = my_total;
    s_promo[threadIdx.x] = my_promo;
    __syncthreads();

    // intra‑block reduction
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_total[threadIdx.x] += s_total[threadIdx.x + stride];
            s_promo[threadIdx.x] += s_promo[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // atomic add block results to global counters
    if (threadIdx.x == 0) {
        atomicAdd(out_total, s_total[0]);
        atomicAdd(out_promo, s_promo[0]);
    }
}

// Launcher called from Python. Returns the final ratio as a double.
double promo_launcher(
    torch::Tensor extprice,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor is_promo,
    int32_t lo_day,
    int32_t hi_day)
{
    // ------------------------------------------------------------------
    // sanity checks & device placement
    // ------------------------------------------------------------------
    TORCH_CHECK(extprice.scalar_type() == torch::kFloat64, "extprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(is_promo.scalar_type() == torch::kByte, "is_promo must be uint8 (Byte)");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");

    // Ensure tensors are on CUDA and contiguous
    if (!extprice.is_cuda()) extprice = extprice.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!is_promo.is_cuda()) is_promo = is_promo.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();

    extprice = extprice.contiguous();
    discount = discount.contiguous();
    is_promo = is_promo.contiguous();
    shipdate_days = shipdate_days.contiguous();

    int64_t N = extprice.numel();
    auto options = extprice.options();

    // output buffer: [total, promo]
    torch::Tensor out = torch::zeros({2}, options);
    double* out_total_ptr = out.data_ptr<double>();
    double* out_promo_ptr = out_total_ptr + 1;  // contiguous layout

    // launch configuration
    const int threads = BLOCK_SIZE;
    const int blocks = static_cast<int>((N + threads - 1) / threads);

    promo_kernel<<<blocks, threads>>>(
        extprice.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        is_promo.data_ptr<uint8_t>(),
        lo_day,
        hi_day,
        out_total_ptr,
        out_promo_ptr,
        N);

    // synchronize before reading results
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA kernel launch failure: ") + cudaGetErrorString(err));
    }
    cudaDeviceSynchronize();

    double total = out_total_ptr[0];
    double promo = out_promo_ptr[0];

    double ratio = (total != 0.0) ? (100.0 * promo / total) : 0.0;
    return ratio;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("promo_launcher", &promo_launcher,
          "Fused promotion‑revenue ratio kernel (CUDA)");
}
'''

# ----------------------------------------------------------------------
# Helper to compile / load the CUDA extension exactly once.
# ----------------------------------------------------------------------
def _load_cuda():
    """Write the CUDA source to a temporary file and compile it with
    ``torch.utils.cpp_extension.load``. Returns the loaded module."""
    tmpdir = tempfile.mkdtemp(prefix="promo_cuda_")
    cu_path = os.path.join(tmpdir, "promo_kernel.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="promo_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
    )

# Load (or rebuild) the compiled extension.
_EXT = _load_cuda()


def _launch_promo(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Calls the fused CUDA kernel and wraps the returned ``double`` as a
    ``torch.Tensor`` (scalar, float64, on the same device as the inputs).
    """
    ratio = _EXT.promo_launcher(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return torch.tensor(ratio, dtype=torch.float64, device=l_extendedprice.device)


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Core compute: fused filter‑project‑aggregate kernel that returns the
    promotional‑revenue percentage (scalar ``torch.Tensor``). This replaces the
    eager‑mode PyTorch implementation with a single CUDA pass, reducing HBM
    traffic and eliminating the separate ``torch.sum`` reductions.
    """
    return _launch_promo(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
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

    # Pre‑compute promo flag on the part side before the join
    part_proj = cudf.DataFrame(
        {
            "p_partkey": df_part["p_partkey"],
            "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
        }
    )

    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    l_shipdate_days_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_extendedprice_t = torch.as_tensor(
        joined["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount_t = torch.as_tensor(
        joined["l_discount"].to_cupy(), dtype=torch.float64
    )
    # Cast promo flag to uint8 (Byte) so the CUDA kernel receives the expected type
    p_type_is_promo_t = torch.as_tensor(
        joined["p_type_is_promo"].astype("bool").to_cupy(), dtype=torch.uint8
    )

    res = _query_core(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return float(res.item())
