import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#define BLOCK_SIZE 1024

__global__ void build_part_lookup_kernel(
    const int64_t* __restrict__ p_partkey,
    const bool* __restrict__ p_is_promo,
    bool* __restrict__ present_lookup,
    bool* __restrict__ promo_lookup,
    int64_t n_part,
    int64_t lookup_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_part) {
        int64_t key = p_partkey[idx];
        if (key >= 0 && key < lookup_size) {
            present_lookup[key] = true;
            promo_lookup[key] = p_is_promo[idx];
        }
    }
}

__global__ void q14_lookup_scan_kernel(
    const double* __restrict__ l_extendedprice,
    const double* __restrict__ l_discount,
    const int32_t* __restrict__ l_shipdate_days,
    const int64_t* __restrict__ l_partkey,
    const bool* __restrict__ present_lookup,
    const bool* __restrict__ promo_lookup,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    int64_t lookup_size,
    double* __restrict__ out_totals,
    int64_t n_lineitem
) {
    __shared__ double total_s[BLOCK_SIZE];
    __shared__ double promo_s[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    double my_total = 0.0;
    double my_promo = 0.0;

    if (idx < n_lineitem) {
        int32_t sd = l_shipdate_days[idx];

        if (sd >= shipdate_lo_days && sd < shipdate_hi_days) {
            int64_t key = l_partkey[idx];

            if (key >= 0 && key < lookup_size && present_lookup[key]) {
                double revenue = l_extendedprice[idx] * (1.0 - l_discount[idx]);
                my_total = revenue;
                if (promo_lookup[key]) {
                    my_promo = revenue;
                }
            }
        }
    }

    total_s[tid] = my_total;
    promo_s[tid] = my_promo;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            total_s[tid] += total_s[tid + s];
            promo_s[tid] += promo_s[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_totals, total_s[0]);
        atomicAdd(out_totals + 1, promo_s[0]);
    }
}

double q14_launcher(
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor l_shipdate_days,
    torch::Tensor l_partkey,
    torch::Tensor p_partkey,
    torch::Tensor p_is_promo,
    int32_t shipdate_lo_days,
    int32_t shipdate_hi_days,
    int64_t lookup_size
) {
    if (!l_extendedprice.is_cuda()) l_extendedprice = l_extendedprice.to(torch::kCUDA);
    if (!l_discount.is_cuda()) l_discount = l_discount.to(torch::kCUDA);
    if (!l_shipdate_days.is_cuda()) l_shipdate_days = l_shipdate_days.to(torch::kCUDA);
    if (!l_partkey.is_cuda()) l_partkey = l_partkey.to(torch::kCUDA);
    if (!p_partkey.is_cuda()) p_partkey = p_partkey.to(torch::kCUDA);
    if (!p_is_promo.is_cuda()) p_is_promo = p_is_promo.to(torch::kCUDA);

    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    l_shipdate_days = l_shipdate_days.contiguous();
    l_partkey = l_partkey.contiguous();
    p_partkey = p_partkey.contiguous();
    p_is_promo = p_is_promo.contiguous();

    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(l_shipdate_days.scalar_type() == torch::kInt32, "l_shipdate_days must be int32 epoch days");
    TORCH_CHECK(l_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(p_partkey.scalar_type() == torch::kInt64, "p_partkey must be int64");
    TORCH_CHECK(p_is_promo.scalar_type() == torch::kBool, "p_is_promo must be bool");

    int64_t n_lineitem = l_extendedprice.numel();
    int64_t n_part = p_partkey.numel();

    TORCH_CHECK(l_discount.numel() == n_lineitem, "l_discount length mismatch");
    TORCH_CHECK(l_shipdate_days.numel() == n_lineitem, "l_shipdate_days length mismatch");
    TORCH_CHECK(l_partkey.numel() == n_lineitem, "l_partkey length mismatch");
    TORCH_CHECK(p_is_promo.numel() == n_part, "p_is_promo length mismatch");
    TORCH_CHECK(lookup_size > 0, "lookup_size must be positive");

    auto bool_opts = p_partkey.options().dtype(torch::kBool);
    torch::Tensor present_lookup = torch::zeros({lookup_size}, bool_opts);
    torch::Tensor promo_lookup = torch::zeros({lookup_size}, bool_opts);

    int build_blocks = static_cast<int>((n_part + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (build_blocks > 0) {
        build_part_lookup_kernel<<<build_blocks, BLOCK_SIZE>>>(
            p_partkey.data_ptr<int64_t>(),
            p_is_promo.data_ptr<bool>(),
            present_lookup.data_ptr<bool>(),
            promo_lookup.data_ptr<bool>(),
            n_part,
            lookup_size
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    auto out_opts = l_extendedprice.options().dtype(torch::kFloat64);
    torch::Tensor out_totals = torch::zeros({2}, out_opts);

    int scan_blocks = static_cast<int>((n_lineitem + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (scan_blocks > 0) {
        q14_lookup_scan_kernel<<<scan_blocks, BLOCK_SIZE>>>(
            l_extendedprice.data_ptr<double>(),
            l_discount.data_ptr<double>(),
            l_shipdate_days.data_ptr<int32_t>(),
            l_partkey.data_ptr<int64_t>(),
            present_lookup.data_ptr<bool>(),
            promo_lookup.data_ptr<bool>(),
            shipdate_lo_days,
            shipdate_hi_days,
            lookup_size,
            out_totals.data_ptr<double>(),
            n_lineitem
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    double total = out_totals[0].item<double>();
    double promo = out_totals[1].item<double>();
    return 100.0 * promo / total;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher, "TPC-H Q14 promo revenue via CUDA lookup scan");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded .cu source on disk."""
    tmpdir = tempfile.mkdtemp(prefix="q14_cuda_")
    cu_path = os.path.join(tmpdir, "_q14_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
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
    l_partkey: torch.Tensor,
    p_partkey: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    lookup_size: int,
) -> torch.Tensor:
    """
    Runs the bulk query work in hand-written CUDA.

    The CUDA launcher first builds device-side part-key lookup tables for join presence
    and PROMO status, then performs one fused memory-bound scan over lineitem:
    date filter, part-key lookup join, revenue projection, and two FP64 reductions.
    This avoids materializing the large cuDF join and avoids separate PyTorch mask,
    multiply, where, and sum kernels.
    """
    result = _EXT.q14_launcher(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        l_partkey,
        p_partkey,
        p_type_is_promo,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
        int(lookup_size),
    )
    return torch.tensor(result, dtype=torch.float64, device=l_extendedprice.device)


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL:
        SELECT
            100.00 * sum(
                CASE WHEN p_type LIKE 'PROMO%' THEN
                    l_extendedprice * (1 - l_discount)
                ELSE
                    0
                END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue
        FROM
            lineitem,
            part
        WHERE
            l_partkey = p_partkey
            AND l_shipdate >= date '1995-09-01'
            AND l_shipdate < CAST('1995-10-01' AS date);

    Description:
        Computes the percentage of revenue from promotional parts shipped in the
        requested date range. cuDF is used only for string prefix evaluation
        (`p_type LIKE 'PROMO%'`) and date-to-epoch-day conversion. The large join
        and aggregation are rewritten as a CUDA lookup scan: a device lookup table
        for part keys replaces materializing the lineitem/part join, and a single
        fused CUDA scan performs date filtering, join presence checks, revenue
        projection, and FP64 block reductions with one atomic add per block. This
        is faster for the memory-bound hot path because it reads fewer HBM bytes
        and avoids large intermediate joined columns and PyTorch temporaries.

    Params:
        tables (dict[str, cudf.DataFrame]): Contains "lineitem" and "part".
        shipdate_lo (str): Inclusive lower bound on l_shipdate.
        shipdate_hi (str): Exclusive upper bound on l_shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    if len(df_lineitem) == 0 or len(df_part) == 0:
        return float("nan")

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    p_type_is_promo = df_part["p_type"].str.startswith("PROMO")
    max_partkey = int(df_part["p_partkey"].max())
    lookup_size = max_partkey + 1

    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(),
        dtype=torch.float64,
    )
    l_discount_t = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(),
        dtype=torch.float64,
    )
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    l_partkey_t = torch.as_tensor(
        df_lineitem["l_partkey"].to_cupy(),
        dtype=torch.int64,
    )
    p_partkey_t = torch.as_tensor(
        df_part["p_partkey"].to_cupy(),
        dtype=torch.int64,
    )
    p_type_is_promo_t = torch.as_tensor(
        p_type_is_promo.astype("bool").to_cupy(),
        dtype=torch.bool,
    )

    res = _query_core(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        l_partkey_t,
        p_partkey_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
        lookup_size,
    )
    return float(res.item())
