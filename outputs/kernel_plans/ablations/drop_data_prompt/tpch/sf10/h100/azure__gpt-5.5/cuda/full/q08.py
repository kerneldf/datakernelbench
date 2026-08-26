from __future__ import annotations

import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q8_agg_kernel(
    const int32_t* __restrict__ year_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int8_t* __restrict__ target_ptr,
    double* __restrict__ sum_total_ptr,
    double* __restrict__ sum_target_ptr,
    double* __restrict__ count_ptr,
    int64_t n_elements,
    int32_t min_year,
    int32_t n_years
) {
    __shared__ double sh_total[BLOCK_SIZE];
    __shared__ double sh_target[BLOCK_SIZE];
    __shared__ double sh_count[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    int32_t bin = -1;
    double volume = 0.0;
    double target_volume = 0.0;

    if (idx < n_elements) {
        const int32_t yr = year_ptr[idx];
        bin = yr - min_year;
        if (bin >= 0 && bin < n_years) {
            const double price = price_ptr[idx];
            const double disc = discount_ptr[idx];
            volume = price * (1.0 - disc);
            target_volume = (target_ptr[idx] != 0) ? volume : 0.0;
        }
    }

    for (int32_t b = 0; b < n_years; ++b) {
        const bool in_bin = (bin == b);
        sh_total[tid] = in_bin ? volume : 0.0;
        sh_target[tid] = in_bin ? target_volume : 0.0;
        sh_count[tid] = in_bin ? 1.0 : 0.0;
        __syncthreads();

        for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sh_total[tid] += sh_total[tid + stride];
                sh_target[tid] += sh_target[tid + stride];
                sh_count[tid] += sh_count[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            const double block_total = sh_total[0];
            const double block_target = sh_target[0];
            const double block_count = sh_count[0];
            if (block_count != 0.0) {
                atomicAdd(sum_total_ptr + b, block_total);
                atomicAdd(sum_target_ptr + b, block_target);
                atomicAdd(count_ptr + b, block_count);
            }
        }
        __syncthreads();
    }
}

std::vector<torch::Tensor> q8_agg_launcher(
    torch::Tensor years,
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor is_target,
    int32_t min_year,
    int32_t n_years
) {
    TORCH_CHECK(years.scalar_type() == torch::kInt32, "years must be int32");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(is_target.scalar_type() == torch::kInt8, "is_target must be int8");
    TORCH_CHECK(n_years >= 0, "n_years must be non-negative");

    if (!years.is_cuda()) {
        years = years.to(torch::kCUDA);
    }
    if (!price.is_cuda()) {
        price = price.to(torch::kCUDA);
    }
    if (!discount.is_cuda()) {
        discount = discount.to(torch::kCUDA);
    }
    if (!is_target.is_cuda()) {
        is_target = is_target.to(torch::kCUDA);
    }

    years = years.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();
    is_target = is_target.contiguous();

    const int64_t n = years.numel();
    TORCH_CHECK(price.numel() == n, "price length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(is_target.numel() == n, "is_target length mismatch");

    c10::cuda::CUDAGuard device_guard(years.device());

    auto out_opts = price.options().dtype(torch::kFloat64);
    torch::Tensor sum_total = torch::zeros({static_cast<int64_t>(n_years)}, out_opts);
    torch::Tensor sum_target = torch::zeros({static_cast<int64_t>(n_years)}, out_opts);
    torch::Tensor counts = torch::zeros({static_cast<int64_t>(n_years)}, out_opts);

    if (n > 0 && n_years > 0) {
        const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(years.get_device());

        q8_agg_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            years.data_ptr<int32_t>(),
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            is_target.data_ptr<int8_t>(),
            sum_total.data_ptr<double>(),
            sum_target.data_ptr<double>(),
            counts.data_ptr<double>(),
            n,
            min_year,
            n_years
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {sum_total, sum_target, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_agg_launcher", &q8_agg_launcher, "TPC-H Q8 fused volume and year aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the hand-written CUDA extension from the in-module source string."""
    root = os.path.join(tempfile.gettempdir(), "q8_cuda_ext_full_h100")
    build_dir = os.path.join(root, "build")
    cu_path = os.path.join(root, "_q8_kernels.cu")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q8_cuda_ext_full_h100",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _query_core(
    o_year: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    is_target_nation: torch.Tensor,
    min_year: int,
    n_years: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs the numeric hot path on GPU in a fused CUDA kernel.

    The CUDA kernel scans joined rows once, computes volume
    ``l_extendedprice * (1 - l_discount)`` in registers, reduces total and
    target-nation volume into fixed year bins, and performs only block-level
    global atomics. Small output compaction and division are done with PyTorch
    tensor operations on GPU. This avoids the reference plan's separate eager
    volume materialization, ``torch.unique``, and scatter-add passes.
    """
    if n_years <= 0:
        device = l_extendedprice.device
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
        )

    sum_total, sum_target, counts = _EXT.q8_agg_launcher(
        o_year.contiguous(),
        l_extendedprice.contiguous(),
        l_discount.contiguous(),
        is_target_nation.contiguous(),
        int(min_year),
        int(n_years),
    )

    years_all = torch.arange(
        int(min_year),
        int(min_year) + int(n_years),
        dtype=torch.int32,
        device=sum_total.device,
    )
    present = counts > 0.0
    years = years_all[present]
    mkt_share = sum_target[present] / sum_total[present]
    return years, mkt_share


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT o_year,
               sum(CASE WHEN nation = 'BRAZIL' THEN volume ELSE 0 END)
               / sum(volume) AS mkt_share
        FROM (
            SELECT extract(year FROM o_orderdate) AS o_year,
                   l_extendedprice * (1 - l_discount) AS volume,
                   n2.n_name AS nation
            FROM part, supplier, lineitem, orders, customer, nation n1,
                 nation n2, region
            WHERE p_partkey = l_partkey
              AND s_suppkey = l_suppkey
              AND l_orderkey = o_orderkey
              AND o_custkey = c_custkey
              AND c_nationkey = n1.n_nationkey
              AND n1.n_regionkey = r_regionkey
              AND r_name = 'AMERICA'
              AND s_nationkey = n2.n_nationkey
              AND o_orderdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
              AND p_type = 'ECONOMY ANODIZED STEEL'
        ) AS all_nations
        GROUP BY o_year
        ORDER BY o_year;

    Description:
        TPC-H Q8 market-share query. cuDF performs the relational work that is
        string-heavy or join-heavy: region/nation/customer/order/part/lineitem
        filtering and joins. The bulk numeric projection and aggregation run in
        one hand-written CUDA kernel: it scans the compact joined rows once,
        computes volume in registers, and block-reduces into year bins before
        global atomics. This is faster for the memory-bound hot path because it
        eliminates separate PyTorch volume, unique, and scatter-add passes and
        avoids materializing a volume column.

    Params:
        tables (dict[str, cudf.DataFrame]): TPC-H input tables keyed by table
            name: part, supplier, lineitem, orders, customer, nation, region.
        region_name (str): Customer-side region filter.
        part_type (str): Part type filter.
        nation_name (str): Supplier nation whose market share is computed.
        orderdate_lo (str): Inclusive order-date lower bound.
        orderdate_hi (str): Inclusive order-date upper bound.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    min_year = int(pd.to_datetime(orderdate_lo).year)
    max_year = int(pd.to_datetime(orderdate_hi).year)
    n_years = max(0, max_year - min_year + 1)

    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    supplier_nation = df_supplier[["s_suppkey", "s_nationkey"]]
    li = li.merge(supplier_nation, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "s_nationkey"]
    ]

    target_nationkeys = df_nation[df_nation["n_name"] == nation_name]["n_nationkey"]
    is_target = li["s_nationkey"].isin(target_nationkeys).astype("int8")

    o_year_series = li["o_orderdate"].dt.year.astype("int32")
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    target_t = torch.as_tensor(is_target.to_cupy(), dtype=torch.int8)

    years_t, mkt_share_t = _query_core(
        o_year_t,
        price_t,
        disc_t,
        target_t,
        min_year,
        n_years,
    )

    return cudf.DataFrame(
        {
            "o_year": years_t,
            "mkt_share": mkt_share_t,
        }
    )
