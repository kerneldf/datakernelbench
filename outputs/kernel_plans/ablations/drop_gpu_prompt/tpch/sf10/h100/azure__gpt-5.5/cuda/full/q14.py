import os
import tempfile
from typing import Any

import cupy as cp
import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#define BLOCK_SIZE 1024

__global__ void q14_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ shipdate_ptr,
    const int64_t* __restrict__ line_partkey_ptr,
    const int32_t* __restrict__ part_count_ptr,
    const int32_t* __restrict__ promo_count_ptr,
    int64_t lookup_size,
    int32_t date_lo,
    int32_t date_hi,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double block_total[BLOCK_SIZE];
    __shared__ double block_promo[BLOCK_SIZE];

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double my_total = 0.0;
    double my_promo = 0.0;

    if (idx < n_elements) {
        int32_t ship_day = shipdate_ptr[idx];

        if ((ship_day >= date_lo) && (ship_day < date_hi)) {
            int64_t part_key = line_partkey_ptr[idx];

            if ((part_key >= 0) && (part_key < lookup_size)) {
                int32_t match_count = part_count_ptr[part_key];

                if (match_count != 0) {
                    double revenue = price_ptr[idx] * (1.0 - discount_ptr[idx]);
                    int32_t promo_count = promo_count_ptr[part_key];

                    my_total = revenue * static_cast<double>(match_count);
                    my_promo = revenue * static_cast<double>(promo_count);
                }
            }
        }
    }

    block_total[threadIdx.x] = my_total;
    block_promo[threadIdx.x] = my_promo;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            block_total[threadIdx.x] += block_total[threadIdx.x + stride];
            block_promo[threadIdx.x] += block_promo[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(out_ptr, block_total[0]);
        atomicAdd(out_ptr + 1, block_promo[0]);
    }
}

double q14_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor shipdate_days,
    torch::Tensor line_partkey,
    torch::Tensor part_count,
    torch::Tensor promo_count,
    int32_t date_lo,
    int32_t date_hi
) {
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "l_extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "l_discount must be float64");
    TORCH_CHECK(shipdate_days.scalar_type() == torch::kInt32, "l_shipdate days must be int32");
    TORCH_CHECK(line_partkey.scalar_type() == torch::kInt64, "l_partkey must be int64");
    TORCH_CHECK(part_count.scalar_type() == torch::kInt32, "part_count must be int32");
    TORCH_CHECK(promo_count.scalar_type() == torch::kInt32, "promo_count must be int32");

    if (!price.is_cuda()) price = price.cuda();
    if (!discount.is_cuda()) discount = discount.cuda();
    if (!shipdate_days.is_cuda()) shipdate_days = shipdate_days.cuda();
    if (!line_partkey.is_cuda()) line_partkey = line_partkey.cuda();
    if (!part_count.is_cuda()) part_count = part_count.cuda();
    if (!promo_count.is_cuda()) promo_count = promo_count.cuda();

    price = price.contiguous();
    discount = discount.contiguous();
    shipdate_days = shipdate_days.contiguous();
    line_partkey = line_partkey.contiguous();
    part_count = part_count.contiguous();
    promo_count = promo_count.contiguous();

    int64_t n = price.numel();
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(shipdate_days.numel() == n, "shipdate length mismatch");
    TORCH_CHECK(line_partkey.numel() == n, "partkey length mismatch");
    TORCH_CHECK(promo_count.numel() == part_count.numel(), "part lookup length mismatch");

    if (n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    auto out = torch::zeros({2}, price.options().dtype(torch::kFloat64));
    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    q14_kernel<<<blocks, BLOCK_SIZE>>>(
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        shipdate_days.data_ptr<int32_t>(),
        line_partkey.data_ptr<int64_t>(),
        part_count.data_ptr<int32_t>(),
        promo_count.data_ptr<int32_t>(),
        static_cast<int64_t>(part_count.numel()),
        date_lo,
        date_hi,
        out.data_ptr<double>(),
        n
    );

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "q14_kernel launch failed: ", cudaGetErrorString(err));

    double total = out[0].item<double>();
    double promo = out[1].item<double>();
    return 100.0 * promo / total;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q14_launcher", &q14_launcher, "TPC-H Q14 promotional revenue percentage (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the in-module .cu source.

    Runs on the host at import time. The generated CUDA kernel performs the hot
    lineitem scan, date filter, part-key lookup, revenue projection, and two
    reductions in one GPU pass to avoid the large cuDF join materialization and
    multiple eager PyTorch kernels used by the reference.
    """
    tmpdir = tempfile.mkdtemp(prefix="q14_cuda_")
    cu_path = os.path.join(tmpdir, "_q14_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)

    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q14_promo_revenue_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT: Any = _load_cuda()


def _build_part_count_lookups(df_part: cudf.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """Build dense GPU lookup arrays for the part-side join.

    cuDF evaluates the string predicate ``p_type LIKE 'PROMO%'``. CuPy builds
    dense int32 arrays indexed by ``p_partkey``: total matching part rows and
    promotional matching part rows. The CUDA scan can then replace the large
    lineitem-part join with O(1) GPU lookups per date-qualified lineitem row.
    Counts, rather than booleans, preserve SQL inner-join multiplicity if a
    non-standard input contains duplicate part keys.
    """
    if len(df_part) == 0:
        empty_count = cp.zeros(0, dtype=cp.int32)
        return (
            torch.as_tensor(empty_count, dtype=torch.int32),
            torch.as_tensor(empty_count.copy(), dtype=torch.int32),
        )

    max_partkey = int(df_part["p_partkey"].max())
    if max_partkey < 0:
        empty_count = cp.zeros(0, dtype=cp.int32)
        return (
            torch.as_tensor(empty_count, dtype=torch.int32),
            torch.as_tensor(empty_count.copy(), dtype=torch.int32),
        )

    part_keys_cp = df_part["p_partkey"].to_cupy()
    promo_i_cp = (
        df_part["p_type"]
        .str.startswith("PROMO")
        .fillna(False)
        .astype("int32")
        .to_cupy()
    )

    part_count_cp = cp.zeros(max_partkey + 1, dtype=cp.int32)
    promo_count_cp = cp.zeros(max_partkey + 1, dtype=cp.int32)

    cp.add.at(part_count_cp, part_keys_cp, cp.int32(1))
    cp.add.at(promo_count_cp, part_keys_cp, promo_i_cp)

    return (
        torch.as_tensor(part_count_cp, dtype=torch.int32),
        torch.as_tensor(promo_count_cp, dtype=torch.int32),
    )


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    l_partkey: torch.Tensor,
    part_count: torch.Tensor,
    promo_count: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> float:
    """Run the hot Q14 scan/reduction in a fused CUDA kernel.

    The GPU kernel scans lineitem columns coalesced, first tests the low-cost
    date predicate, conditionally loads part/revenue columns only for qualifying
    dates, applies dense part-key lookup counts, and performs block reductions
    with one atomic add per block for total and promotional revenue. This avoids
    materializing the joined table and avoids separate mask, projection, where,
    and sum kernels.
    """
    return float(
        _EXT.q14_launcher(
            l_extendedprice,
            l_discount,
            l_shipdate_days,
            l_partkey,
            part_count,
            promo_count,
            int(shipdate_lo_days),
            int(shipdate_hi_days),
        )
    )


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
        requested date range. cuDF handles string evaluation on ``part.p_type``
        and date conversion to int32 epoch days. The bulk lineitem filter,
        join-equivalent part-key lookup, revenue projection, and aggregation run
        in one hand-written CUDA kernel. This is faster than the reference for
        this memory-bound query because it avoids materializing the large cuDF
        join and fuses filter/project/aggregate into a single coalesced GPU scan
        with block-level reductions.

    Params:
        tables (dict[str, cudf.DataFrame]): input TPC-H tables containing
            ``lineitem`` and ``part``.
        shipdate_lo (str): inclusive lower bound on ``l_shipdate``.
        shipdate_hi (str): exclusive upper bound on ``l_shipdate``.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    part_count_t, promo_count_t = _build_part_count_lookups(df_part)

    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(),
        dtype=torch.float64,
    )
    l_discount_t = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(),
        dtype=torch.float64,
    )
    l_partkey_t = torch.as_tensor(
        df_lineitem["l_partkey"].to_cupy(),
        dtype=torch.int64,
    )
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )

    return _query_core(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        l_partkey_t,
        part_count_t,
        promo_count_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
