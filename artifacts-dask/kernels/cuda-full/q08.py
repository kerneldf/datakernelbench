import os
import tempfile
from typing import Any

import cudf
import dask_cudf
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

__device__ __forceinline__ int64_t floor_div_i64(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if ((r != 0) && ((r < 0) != (b < 0))) {
        --q;
    }
    return q;
}

__device__ __forceinline__ int32_t days_to_year_i32(int32_t days_since_epoch) {
    int64_t z = static_cast<int64_t>(days_since_epoch) + 719468LL;
    int64_t era = floor_div_i64(z, 146097LL);
    int64_t doe = z - era * 146097LL;
    int64_t yoe = (doe - doe / 1460LL + doe / 36524LL - doe / 146096LL) / 365LL;
    int64_t y = yoe + era * 400LL;
    int64_t doy = doe - (365LL * yoe + yoe / 4LL - yoe / 100LL);
    int64_t mp = (5LL * doy + 2LL) / 153LL;
    int64_t month = (mp < 10LL) ? (mp + 3LL) : (mp - 9LL);
    int64_t year = y + ((month <= 2LL) ? 1LL : 0LL);
    return static_cast<int32_t>(year);
}

__global__ void q8_year_agg_kernel(
    const int32_t* __restrict__ order_day,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    const int8_t* __restrict__ is_target,
    int32_t start_year,
    int32_t n_years,
    double* __restrict__ numerator,
    double* __restrict__ denominator,
    int64_t n_elements
) {
    __shared__ double sh_num[BLOCK_SIZE];
    __shared__ double sh_den[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    double volume = 0.0;
    int32_t year_offset = -1;
    int8_t target = 0;

    if (idx < n_elements) {
        const int32_t od = order_day[idx];
        const double price = extendedprice[idx];
        const double disc = discount[idx];
        volume = price * (1.0 - disc);
        const int32_t yr = days_to_year_i32(od);
        year_offset = yr - start_year;
        target = is_target[idx];
    }

    for (int32_t g = 0; g < n_years; ++g) {
        const bool in_group = (year_offset == g);
        const double den_val = in_group ? volume : 0.0;
        const double num_val = (in_group && target != 0) ? volume : 0.0;

        sh_den[tid] = den_val;
        sh_num[tid] = num_val;
        __syncthreads();

        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                sh_den[tid] += sh_den[tid + s];
                sh_num[tid] += sh_num[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            atomicAdd(denominator + g, sh_den[0]);
            atomicAdd(numerator + g, sh_num[0]);
        }
        __syncthreads();
    }
}

std::vector<torch::Tensor> q8_year_agg_launcher(
    torch::Tensor order_day,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    torch::Tensor is_target,
    int32_t start_year,
    int32_t n_years
) {
    TORCH_CHECK(n_years > 0, "n_years must be positive");
    TORCH_CHECK(order_day.is_cuda(), "order_day must be CUDA");
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be CUDA");
    TORCH_CHECK(is_target.is_cuda(), "is_target must be CUDA");

    TORCH_CHECK(order_day.scalar_type() == torch::kInt32, "order_day must be int32");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(is_target.scalar_type() == torch::kInt8, "is_target must be int8");

    order_day = order_day.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();
    is_target = is_target.contiguous();

    const int64_t n = order_day.numel();
    TORCH_CHECK(extendedprice.numel() == n, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n, "discount length mismatch");
    TORCH_CHECK(is_target.numel() == n, "is_target length mismatch");

    auto out_opts = extendedprice.options().dtype(torch::kFloat64);
    torch::Tensor numerator = torch::zeros({n_years}, out_opts);
    torch::Tensor denominator = torch::zeros({n_years}, out_opts);

    if (n > 0) {
        const int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q8_year_agg_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            order_day.data_ptr<int32_t>(),
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            is_target.data_ptr<int8_t>(),
            start_year,
            n_years,
            numerator.data_ptr<double>(),
            denominator.data_ptr<double>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {numerator, denominator};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q8_year_agg_launcher", &q8_year_agg_launcher, "TPC-H Q8 per-year market-share partial aggregation (CUDA)");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Compile the CUDA extension from the embedded source on the local worker."""
    tmpdir = tempfile.mkdtemp(prefix="q8_cuda_")
    cu_path = os.path.join(tmpdir, "_q8_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q8_marketshare_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Lazy-load the compiled CUDA extension; only compiled kernels are cached."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_agg(
    order_day: torch.Tensor,
    extendedprice: torch.Tensor,
    discount: torch.Tensor,
    nation_is_target: torch.Tensor,
    start_year: int,
    n_years: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for the partition aggregation.

    Runs entirely on CUDA tensors via the hand-written extension.  It fuses
    year extraction, volume projection, target-nation CASE selection, and
    per-year numerator/denominator reduction into one memory pass, avoiding
    Torch unique/scatter temporaries from the reference implementation.
    """
    numerator, denominator = _get_ext().q8_year_agg_launcher(
        order_day,
        extendedprice,
        discount,
        nation_is_target,
        int(start_year),
        int(n_years),
    )
    years = torch.arange(
        int(start_year),
        int(start_year) + int(n_years),
        device=extendedprice.device,
        dtype=torch.int32,
    )
    return years, numerator, denominator


def _process_partition_agg(
    df_part: cudf.DataFrame,
    start_year: int,
    n_years: int,
) -> cudf.DataFrame:
    """
    Partition-level cuDF to CUDA-tensor bridge.

    Dask-cuDF supplies one joined partition.  This function converts the four
    required columns to contiguous GPU tensors, normalizes order dates to int32
    epoch days, then launches the fused CUDA aggregation.  It returns only a
    tiny fixed per-year partial table for the final dask-cuDF reduction.
    """
    order_day = (df_part["o_orderdate"].astype("int64") // 86400).astype("int32")
    is_target = df_part["is_target"].astype("int8")

    o_year, numerator, denominator = _query_core_agg(
        torch.as_tensor(order_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(is_target.to_cupy(), dtype=torch.int8),
        int(start_year),
        int(n_years),
    )

    return cudf.DataFrame(
        {
            "o_year": cudf.Series(o_year),
            "numerator": cudf.Series(numerator),
            "denominator": cudf.Series(denominator),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    target_nation: str = "BRAZIL",
    start_date: str = "1995-01-01",
    end_date: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            o_year,
            sum(
                CASE WHEN nation = 'BRAZIL' THEN
                    volume
                ELSE
                    0
                END) / sum(volume) AS mkt_share
        FROM (
            SELECT
                extract(year FROM o_orderdate) AS o_year,
                l_extendedprice * (1 - l_discount) AS volume,
                n2.n_name AS nation
            FROM
                part,
                supplier,
                lineitem,
                orders,
                customer,
                nation n1,
                nation n2,
                region
            WHERE
                p_partkey = l_partkey
                AND s_suppkey = l_suppkey
                AND l_orderkey = o_orderkey
                AND o_custkey = c_custkey
                AND c_nationkey = n1.n_nationkey
                AND n1.n_regionkey = r_regionkey
                AND r_name = 'AMERICA'
                AND s_nationkey = n2.n_nationkey
                AND o_orderdate BETWEEN CAST('1995-01-01' AS date)
                AND CAST('1996-12-31' AS date)
                AND p_type = 'ECONOMY ANODIZED STEEL') AS all_nations
        GROUP BY
            o_year
        ORDER BY
            o_year;

    Description:
        Dimension filters and fact joins remain lazy in dask-cuDF.  The supplier
        nation string is converted during the lazy dimension path into an int8
        target flag, so partition kernels avoid string comparison.  Each joined
        partition is reduced by a hand-written CUDA kernel that fuses date-year
        extraction, volume projection, target CASE logic, and small fixed-year
        aggregation in one coalesced scan with block reductions and one global
        atomic per block/year.  The final dask-cuDF groupby combines tiny
        per-partition partials, computes mkt_share, filters zero-denominator
        years, and sorts by o_year.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): TPC-H input tables.
        region_name (str): region filter literal, default 'AMERICA'.
        part_type (str): part type filter literal, default 'ECONOMY ANODIZED STEEL'.
        target_nation (str): supplier nation contributing to numerator.
        start_date (str): inclusive order date lower bound.
        end_date (str): inclusive order date upper bound.
    """
    epoch = pd.Timestamp("1970-01-01")
    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)
    start_day = int((start_ts - epoch) // pd.Timedelta(days=1))
    end_day = int((end_ts - epoch) // pd.Timedelta(days=1))

    empty_out = cudf.DataFrame(
        {
            "o_year": cudf.Series(dtype="int32"),
            "mkt_share": cudf.Series(dtype="float64"),
        }
    )

    if end_day < start_day:
        return empty_out

    start_year = int(start_ts.year)
    end_year = int(end_ts.year)
    n_years = end_year - start_year + 1
    if n_years <= 0:
        return empty_out

    df_region = tables["region"]
    df_nation = tables["nation"]
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    df_region_keys = df_region[df_region["r_name"] == region_name][
        ["r_regionkey"]
    ].rename(columns={"r_regionkey": "n_regionkey"})

    df_n1_region = df_nation[["n_nationkey", "n_regionkey"]].merge(
        df_region_keys,
        on="n_regionkey",
    )[["n_nationkey"]].rename(columns={"n_nationkey": "c_nationkey"})

    df_customer_region = df_customer[["c_custkey", "c_nationkey"]].merge(
        df_n1_region,
        on="c_nationkey",
    )[["c_custkey"]].rename(columns={"c_custkey": "o_custkey"})

    order_day_expr = df_orders["o_orderdate"].astype("int64") // 86400
    df_orders_filtered = df_orders[
        (order_day_expr >= start_day) & (order_day_expr <= end_day)
    ][["o_orderkey", "o_custkey", "o_orderdate"]]

    df_orders_region = df_orders_filtered.merge(
        df_customer_region,
        on="o_custkey",
    )[["o_orderkey", "o_orderdate"]].rename(columns={"o_orderkey": "l_orderkey"})

    df_part_keys = df_part[df_part["p_type"] == part_type][["p_partkey"]].rename(
        columns={"p_partkey": "l_partkey"}
    )

    df_n2 = df_nation[["n_nationkey", "n_name"]]
    df_n2 = df_n2.assign(
        is_target=(df_n2["n_name"] == target_nation).astype("int8")
    )[["n_nationkey", "is_target"]].rename(columns={"n_nationkey": "s_nationkey"})

    df_supplier_nation = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        df_n2,
        on="s_nationkey",
    )[["s_suppkey", "is_target"]].rename(columns={"s_suppkey": "l_suppkey"})

    df_lineitem_pruned = df_lineitem[
        [
            "l_orderkey",
            "l_partkey",
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
        ]
    ]

    joined = df_lineitem_pruned.merge(
        df_part_keys,
        on="l_partkey",
    ).merge(
        df_orders_region,
        on="l_orderkey",
    ).merge(
        df_supplier_nation,
        on="l_suppkey",
    )[
        [
            "o_orderdate",
            "l_extendedprice",
            "l_discount",
            "is_target",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "o_year": cudf.Series(dtype="int32"),
            "numerator": cudf.Series(dtype="float64"),
            "denominator": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        int(start_year),
        int(n_years),
        meta=meta,
    )

    reduced = partials.groupby("o_year")[["numerator", "denominator"]].sum().compute()

    if reduced.shape[0] == 0:
        return empty_out

    out = reduced.reset_index()
    out = out[out["denominator"] != 0.0]
    if out.shape[0] == 0:
        return empty_out

    out["mkt_share"] = out["numerator"] / out["denominator"]
    out = out[["o_year", "mkt_share"]].sort_values("o_year").reset_index(drop=True)
    return out
