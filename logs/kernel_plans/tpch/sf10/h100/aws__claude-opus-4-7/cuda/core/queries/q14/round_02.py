import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define ITEMS_PER_THREAD 8

__global__ void q14_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const bool* __restrict__ promo_ptr,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_promo,
    double* __restrict__ out_total,
    int64_t n_elements
) {
    __shared__ double s_promo[BLOCK_SIZE];
    __shared__ double s_total[BLOCK_SIZE];

    double my_promo = 0.0;
    double my_total = 0.0;

    int64_t base = (int64_t)blockIdx.x * (BLOCK_SIZE * ITEMS_PER_THREAD) + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        int64_t idx = base + (int64_t)i * BLOCK_SIZE;
        if (idx < n_elements) {
            int32_t sd = shipdate_ptr[idx];
            if (sd >= date_lo && sd < date_hi) {
                double price = price_ptr[idx];
                double disc = discount_ptr[idx];
                double rev = price * (1.0 - disc);
                my_total += rev;
                if (promo_ptr[idx]) {
                    my_promo += rev;
                }
            }
        }
    }

    s_promo[threadIdx.x] = my_promo;
    s_total[threadIdx.x] = my_total;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_promo[threadIdx.x] += s_promo[threadIdx.x + s];
            s_total[threadIdx.x] += s_total[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_promo, s_promo[0]);
        atomicAdd(out_total, s_total[0]);
    }
}

torch::Tensor q14_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor promo,
    int64_t date_lo,
    int64_t date_hi
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "shipdate_days must be int32");
    TORCH_CHECK(promo.scalar_type() == torch::kBool, "promo must be bool");

    int64_t n = price.numel();
    auto opts = price.options();
    auto out = torch::zeros({2}, opts);

    if (n > 0) {
        int64_t tile = BLOCK_SIZE * ITEMS_PER_THREAD;
        int blocks = (int)((n + tile - 1) / tile);
        q14_kernel<<<blocks, BLOCK_SIZE>>>(
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            shipdate_days.data_ptr<int32_t>(),
            promo.data_ptr<bool>(),
            (int32_t)date_lo, (int32_t)date_hi,
            out.data_ptr<double>(),
            out.data_ptr<double>() + 1,
            n
        );
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher, "TPC-H Q14 promo revenue (fused CUDA)");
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
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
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
    """Fused CUDA: filter+project+two reductions in one HBM pass."""
    promo_bool = p_type_is_promo if p_type_is_promo.dtype == torch.bool else p_type_is_promo.to(torch.bool)
    sd = l_shipdate_days if l_shipdate_days.dtype == torch.int32 else l_shipdate_days.to(torch.int32)

    out = _EXT.q14_launcher(
        l_extendedprice,
        l_discount,
        sd,
        promo_bool,
        int(shipdate_lo_days),
        int(shipdate_hi_days),
    )
    promo_sum = out[0]
    total = out[1]
    return 100.0 * promo_sum / total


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

    # Pre-filter lineitem by shipdate range BEFORE the join — drastically cuts join input.
    l_ship_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    mask = (l_ship_days >= shipdate_lo_days) & (l_ship_days < shipdate_hi_days)

    li = cudf.DataFrame({
        "l_partkey": df_lineitem["l_partkey"],
        "l_extendedprice": df_lineitem["l_extendedprice"],
        "l_discount": df_lineitem["l_discount"],
        "l_shipdate_days": l_ship_days,
    })[mask]

    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    joined = li.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    l_shipdate_days_t = torch.as_tensor(joined["l_shipdate_days"].to_cupy())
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
