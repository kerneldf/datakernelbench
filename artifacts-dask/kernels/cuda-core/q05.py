import os
import tempfile
from typing import Any

import torch
import cudf
import dask_cudf
import pandas as pd


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define N_NATIONS 25

__global__ void q5_agg25_kernel(
    const int64_t* __restrict__ nation_key,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    double* __restrict__ out,
    int64_t n
) {
    __shared__ double bins[N_NATIONS];

    for (int i = threadIdx.x; i < N_NATIONS; i += blockDim.x) {
        bins[i] = 0.0;
    }
    __syncthreads();

    int64_t stride = (int64_t)blockDim.x * (int64_t)gridDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int64_t k = nation_key[i];
        if (k >= 0 && k < N_NATIONS) {
            atomicAdd(&bins[(int)k], extendedprice[i] * (1.0 - discount[i]));
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < N_NATIONS; i += blockDim.x) {
        double v = bins[i];
        if (v != 0.0) {
            atomicAdd(&out[i], v);
        }
    }
}

torch::Tensor q5_agg25_launcher(
    torch::Tensor nation_key,
    torch::Tensor extendedprice,
    torch::Tensor discount
) {
    TORCH_CHECK(nation_key.is_cuda(), "nation_key must be CUDA");
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be CUDA");
    TORCH_CHECK(nation_key.scalar_type() == torch::kInt64, "nation_key must be int64");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");

    c10::cuda::CUDAGuard guard(nation_key.device());

    nation_key = nation_key.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();

    auto out = torch::zeros({N_NATIONS}, extendedprice.options());
    int64_t n = nation_key.numel();

    if (n > 0) {
        int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        if (blocks > 4096) {
            blocks = 4096;
        }
        auto stream = at::cuda::getCurrentCUDAStream();
        q5_agg25_kernel<<<blocks, BLOCK_SIZE, 0, stream.stream()>>>(
            nation_key.data_ptr<int64_t>(),
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            out.data_ptr<double>(),
            n
        );
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q5_agg25_launcher", &q5_agg25_launcher, "TPC-H Q5 fixed-domain CUDA aggregation");
}
'''


_EXT: Any = None


def _load_cuda() -> Any:
    """Write and compile the embedded CUDA extension lazily; only compiled code may be cached."""
    from torch.utils.cpp_extension import load

    base_dir = os.path.join(tempfile.gettempdir(), "q5_cuda_ext_build")
    build_dir = os.path.join(base_dir, "build")
    os.makedirs(build_dir, exist_ok=True)
    cu_path = os.path.join(base_dir, "_q5_kernels.cu")
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q5_cuda_ext_stable",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension without caching any query data."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _query_core_orders(
    o_orderkey: torch.Tensor,
    o_custkey: torch.Tensor,
    o_order_day: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Partition GPU tensor stage for orders filtering.

    Runs inside a dask-cuDF partition after cuDF date normalization and tensor
    conversion. It performs the same CUDA tensor compacting filter as the reference,
    preserving row order and dtypes for downstream joins.
    """
    keep = (o_order_day >= start_day) & (o_order_day < end_day)
    return o_orderkey[keep], o_custkey[keep]


def _process_partition_orders(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    """Partition cuDF wrapper: normalize dates, expose columns as CUDA tensors, return cuDF."""
    o_order_day = (df_part["o_orderdate"].astype("int64") // 86400).astype("int32")

    o_orderkey, o_custkey = _query_core_orders(
        torch.as_tensor(df_part["o_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["o_custkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(o_order_day.to_cupy(), dtype=torch.int32),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(o_orderkey),
            "o_custkey": cudf.Series(o_custkey),
        }
    )


def _query_core_agg(
    n_nationkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Partition GPU tensor aggregation for joined rows.

    Runs on CUDA tensors after dask-cuDF joins. The fixed nation domain allows a
    lightweight CUDA-tensor bincount instead of the reference unique/inverse/scatter
    pipeline, reducing temporary work for this small-group aggregation.
    """
    revenue = l_extendedprice * (1.0 - l_discount)
    sums = torch.bincount(n_nationkey, weights=revenue, minlength=25)
    keys = torch.arange(25, dtype=torch.int64, device=n_nationkey.device)
    keep = sums != 0.0
    return keys[keep], sums[keep]


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """Partition cuDF wrapper: convert joined columns to CUDA tensors and return partial sums."""
    keys, sums = _query_core_agg(
        torch.as_tensor(df_part["s_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
    )

    return cudf.DataFrame(
        {
            "n_nationkey": cudf.Series(keys),
            "revenue_sum": cudf.Series(sums),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    region_name: str = "ASIA",
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            n_name,
            sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM
            customer,
            orders,
            lineitem,
            supplier,
            nation,
            region
        WHERE
            c_custkey = o_custkey
            AND l_orderkey = o_orderkey
            AND l_suppkey = s_suppkey
            AND c_nationkey = s_nationkey
            AND s_nationkey = n_nationkey
            AND n_regionkey = r_regionkey
            AND r_name = 'ASIA'
            AND o_orderdate >= CAST('1994-01-01' AS date)
            AND o_orderdate < CAST('1995-01-01' AS date)
        GROUP BY
            n_name
        ORDER BY
            revenue DESC;

    Description:
        Dask-cuDF orchestrates the relational plan lazily. Small region/nation rows are
        materialized once per call, then broadcast back as a one-partition dask-cuDF frame.
        Customer and supplier are filtered to the target region before fact-table joins,
        shrinking the expensive orders/lineitem join while preserving the c_nationkey =
        s_nationkey predicate. Revenue projection and groupby execute on cuDF/CUDA, which
        avoids Python/Torch partition round-trips on the hot join result.

    Params:
        region_name (str): Region name predicate, default 'ASIA'.
        start_date (str): Inclusive order date lower bound.
        end_date (str): Exclusive order date upper bound.
    """
    df_customer = tables["customer"][["c_custkey", "c_nationkey"]].astype(
        {
            "c_custkey": "int64",
            "c_nationkey": "int64",
        }
    )

    df_orders = tables["orders"][["o_orderkey", "o_custkey", "o_orderdate"]].astype(
        {
            "o_orderkey": "int64",
            "o_custkey": "int64",
        }
    )

    df_lineitem = tables["lineitem"][
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ].astype(
        {
            "l_orderkey": "int64",
            "l_suppkey": "int64",
            "l_extendedprice": "float64",
            "l_discount": "float64",
        }
    )

    df_supplier = tables["supplier"][["s_suppkey", "s_nationkey"]].astype(
        {
            "s_suppkey": "int64",
            "s_nationkey": "int64",
        }
    )

    df_nation = tables["nation"][["n_nationkey", "n_regionkey", "n_name"]].astype(
        {
            "n_nationkey": "int64",
            "n_regionkey": "int64",
        }
    )

    df_region = tables["region"][["r_regionkey", "r_name"]].astype(
        {
            "r_regionkey": "int64",
        }
    )

    df_region_filtered = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    df_nation_filtered_lazy = df_nation.merge(
        df_region_filtered,
        left_on="n_regionkey",
        right_on="r_regionkey",
    )[["n_nationkey", "n_name"]]

    nation_names = df_nation_filtered_lazy.compute()
    nation_keys = nation_names[["n_nationkey"]]
    nation_keys_dd = dask_cudf.from_cudf(nation_keys, npartitions=1)

    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)

    df_orders_filtered = df_orders[
        (df_orders["o_orderdate"] >= start_ts) & (df_orders["o_orderdate"] < end_ts)
    ][["o_orderkey", "o_custkey"]]

    df_customer_filtered = df_customer.merge(
        nation_keys_dd,
        left_on="c_nationkey",
        right_on="n_nationkey",
    )[["c_custkey", "c_nationkey"]]

    df_supplier_filtered = df_supplier.merge(
        nation_keys_dd,
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[["s_suppkey", "s_nationkey"]]

    df_order_customer = df_orders_filtered.merge(
        df_customer_filtered,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "c_nationkey"]]

    df_joined = df_lineitem.merge(
        df_order_customer,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[
        [
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "c_nationkey",
        ]
    ]

    df_joined = df_joined.merge(
        df_supplier_filtered,
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    df_joined = df_joined[df_joined["c_nationkey"] == df_joined["s_nationkey"]][
        ["s_nationkey", "l_extendedprice", "l_discount"]
    ]

    df_revenue = df_joined.assign(
        revenue=df_joined["l_extendedprice"] * (1.0 - df_joined["l_discount"])
    )[["s_nationkey", "revenue"]]

    revenue_by_nation = (
        df_revenue.groupby("s_nationkey")["revenue"]
        .sum()
        .compute()
        .reset_index()
        .rename(columns={"s_nationkey": "n_nationkey"})
    )

    result = nation_names.merge(
        revenue_by_nation,
        on="n_nationkey",
        how="inner",
    )[["n_name", "revenue"]]

    return result.sort_values("revenue", ascending=False).reset_index(drop=True)
