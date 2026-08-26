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
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <vector>

#define BLOCK_SIZE 1024

__global__ void q8_agg_kernel(
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    const int32_t* __restrict__ year_ptr,
    const bool* __restrict__ is_target_ptr,
    int32_t lo_year,
    int32_t num_years,
    double* __restrict__ target_sum_ptr,
    double* __restrict__ total_sum_ptr,
    int64_t n_elements
) {
    extern __shared__ double shmem[];
    double* sh_target = shmem;
    double* sh_total = shmem + num_years;

    for (int g = threadIdx.x; g < num_years; g += blockDim.x) {
        sh_target[g] = 0.0;
        sh_total[g] = 0.0;
    }
    __syncthreads();

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        int32_t y = year_ptr[idx] - lo_year;
        if (y >= 0 && y < num_years) {
            double price = price_ptr[idx];
            double disc = discount_ptr[idx];
            double volume = price * (1.0 - disc);
            atomicAdd(&sh_total[y], volume);
            if (is_target_ptr[idx]) {
                atomicAdd(&sh_target[y], volume);
            }
        }
    }
    __syncthreads();

    for (int g = threadIdx.x; g < num_years; g += blockDim.x) {
        double t = sh_total[g];
        double b = sh_target[g];
        if (t != 0.0) {
            atomicAdd(&total_sum_ptr[g], t);
        }
        if (b != 0.0) {
            atomicAdd(&target_sum_ptr[g], b);
        }
    }
}

std::vector<torch::Tensor> q8_launcher(
    torch::Tensor price,
    torch::Tensor discount,
    torch::Tensor year,
    torch::Tensor is_target,
    int32_t lo_year,
    int32_t num_years
) {
    TORCH_CHECK(price.is_cuda(), "price must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(year.is_cuda(), "year must be a CUDA tensor");
    TORCH_CHECK(is_target.is_cuda(), "is_target must be a CUDA tensor");

    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(year.scalar_type() == torch::kInt32, "year must be int32");
    TORCH_CHECK(is_target.scalar_type() == torch::kBool, "is_target must be bool");

    TORCH_CHECK(price.numel() == discount.numel(), "price and discount length mismatch");
    TORCH_CHECK(price.numel() == year.numel(), "price and year length mismatch");
    TORCH_CHECK(price.numel() == is_target.numel(), "price and is_target length mismatch");
    TORCH_CHECK(num_years >= 0 && num_years <= 2048, "num_years must be in [0, 2048]");

    price = price.contiguous();
    discount = discount.contiguous();
    year = year.contiguous();
    is_target = is_target.contiguous();

    auto out_opts = price.options().dtype(torch::kFloat64);
    auto target_sum = torch::zeros({num_years}, out_opts);
    auto total_sum = torch::zeros({num_years}, out_opts);

    int64_t n = price.numel();
    if (n > 0 && num_years > 0) {
        int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        size_t shared_bytes = static_cast<size_t>(2) * static_cast<size_t>(num_years) * sizeof(double);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();

        q8_agg_kernel<<<blocks, BLOCK_SIZE, shared_bytes, stream>>>(
            price.data_ptr<double>(),
            discount.data_ptr<double>(),
            year.data_ptr<int32_t>(),
            is_target.data_ptr<bool>(),
            lo_year,
            num_years,
            target_sum.data_ptr<double>(),
            total_sum.data_ptr<double>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {target_sum, total_sum};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_launcher", &q8_launcher, "TPC-H Q8 fixed-year market-share aggregation (CUDA)");
}
'''


def _load_cuda() -> Any:
    """Compile the CUDA extension from the in-module source string.

    The device code is written to a real temporary .cu file because PyTorch's
    CUDA extension loader invokes nvcc on filesystem paths. The compiled module
    contains the fused GPU aggregation kernel used by run_query.
    """
    tmpdir = tempfile.mkdtemp(prefix="q8_cuda_")
    cu_path = os.path.join(tmpdir, "_q8_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q8_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


_EXT = _load_cuda()


def _empty_result() -> cudf.DataFrame:
    """Return an empty result with the SQL-required column names and dtypes."""
    return cudf.DataFrame(
        {
            "o_year": cudf.Series([], dtype="int32"),
            "mkt_share": cudf.Series([], dtype="float64"),
        }
    )


def _query_core(
    o_year: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    is_target_nation: torch.Tensor,
    lo_year: int,
    num_years: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate final joined rows on the GPU with a fused CUDA kernel.

    CUDA does the hot path: one coalesced scan of year, price, discount, and
    target-nation flag; volume is projected in registers and accumulated into
    small per-year shared-memory bins, followed by one global atomic per block
    and year. This replaces Torch unique/scatter plus temporary volume/is_brazil
    tensors with a single fused reduction over the compact joined relation.
    """
    if num_years <= 0:
        device = l_extendedprice.device
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
        )

    sums = _EXT.q8_launcher(
        l_extendedprice,
        l_discount,
        o_year,
        is_target_nation,
        int(lo_year),
        int(num_years),
    )
    target_sum = sums[0]
    total_sum = sums[1]

    years = torch.arange(
        int(lo_year),
        int(lo_year) + int(num_years),
        dtype=torch.int32,
        device=l_extendedprice.device,
    )
    nonzero = total_sum != 0.0
    years_out = years[nonzero]
    share_out = target_sum[nonzero] / total_sum[nonzero]
    return years_out, share_out


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_year,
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

    Description: TPC-H Q8 market share. cuDF performs string filters and joins
        where it is strong: small dimension filtering, date filtering, and key
        joins. The final numeric hot path runs in hand-written CUDA: a fused
        scan computes volume and per-year numerator/denominator sums without
        materializing volume, without Torch unique/scatter, and with only
        block-level global atomics. This targets the memory-bound final
        aggregate by reducing passes and temporary GPU memory traffic.

    Params:
        tables (dict[str, cudf.DataFrame]): TPC-H tables keyed by table name.
        region_name (str): Customer-side region filter.
        part_type (str): Part type filter.
        nation_name (str): Supplier nation whose market share is computed.
        orderdate_lo (str): Inclusive order date lower bound.
        orderdate_hi (str): Inclusive order date upper bound.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_ts = pd.to_datetime(orderdate_lo)
    hi_ts = pd.to_datetime(orderdate_hi)
    lo_days = int(lo_ts.timestamp() // 86400)
    hi_days = int(hi_ts.timestamp() // 86400)
    lo_year = int(lo_ts.year)
    hi_year = int(hi_ts.year)
    num_years = hi_year - lo_year + 1

    if hi_days < lo_days or num_years <= 0:
        return _empty_result()

    region_keys = df_region.loc[df_region["r_name"] == region_name, "r_regionkey"]
    n1_keys = df_nation.loc[df_nation["n_regionkey"].isin(region_keys), "n_nationkey"]
    cust_r = df_customer.loc[df_customer["c_nationkey"].isin(n1_keys), ["c_custkey"]]

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders.loc[
        (o_days >= lo_days) & (o_days <= hi_days),
        ["o_orderkey", "o_custkey", "o_orderdate"],
    ]
    orders_f["o_year"] = orders_f["o_orderdate"].dt.year.astype("int32")
    orders_f = orders_f[["o_orderkey", "o_custkey", "o_year"]]
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_year"]
    ]

    part_f = df_part.loc[df_part["p_type"] == part_type, ["p_partkey"]]

    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_year"]
    ]

    target_nation_keys = df_nation.loc[df_nation["n_name"] == nation_name, "n_nationkey"]
    sup_flag = cudf.DataFrame(
        {
            "s_suppkey": df_supplier["s_suppkey"],
            "is_target_nation": df_supplier["s_nationkey"].isin(target_nation_keys).astype("bool"),
        }
    )

    li = li.merge(sup_flag, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_year", "is_target_nation"]
    ]

    if len(li) == 0:
        return _empty_result()

    o_year_t = torch.as_tensor(li["o_year"].to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    is_target_t = torch.as_tensor(li["is_target_nation"].to_cupy(), dtype=torch.bool)

    years_t, mkt_share_t = _query_core(
        o_year_t,
        price_t,
        discount_t,
        is_target_t,
        lo_year,
        num_years,
    )

    return cudf.DataFrame(
        {
            "o_year": years_t,
            "mkt_share": mkt_share_t,
        }
    )
