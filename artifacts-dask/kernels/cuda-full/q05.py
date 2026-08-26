from __future__ import annotations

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
#include <cuda_runtime.h>
#include <cstdint>

#define BLOCK_SIZE 1024
#define NUM_BINS 25
#define WARP_SIZE_Q5 32
#define WARPS_PER_BLOCK (BLOCK_SIZE / WARP_SIZE_Q5)

__global__ void q5_agg25_kernel(
    const int64_t* __restrict__ nation_ptr,
    const double* __restrict__ price_ptr,
    const double* __restrict__ discount_ptr,
    double* __restrict__ out_ptr,
    int64_t n_elements
) {
    __shared__ double warp_bins[WARPS_PER_BLOCK * NUM_BINS];

    int tid = threadIdx.x;
    for (int i = tid; i < WARPS_PER_BLOCK * NUM_BINS; i += blockDim.x) {
        warp_bins[i] = 0.0;
    }
    __syncthreads();

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    if (idx < n_elements) {
        int64_t key64 = nation_ptr[idx];
        if (key64 >= 0 && key64 < NUM_BINS) {
            double rev = price_ptr[idx] * (1.0 - discount_ptr[idx]);
            int warp_id = tid >> 5;
            atomicAdd(&warp_bins[warp_id * NUM_BINS + static_cast<int>(key64)], rev);
        }
    }
    __syncthreads();

    if (tid < NUM_BINS) {
        double sum = 0.0;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            sum += warp_bins[w * NUM_BINS + tid];
        }
        if (sum != 0.0) {
            atomicAdd(&out_ptr[tid], sum);
        }
    }
}

torch::Tensor q5_agg25_launcher(
    torch::Tensor nation,
    torch::Tensor price,
    torch::Tensor discount
) {
    TORCH_CHECK(nation.is_cuda(), "nation must be a CUDA tensor");
    TORCH_CHECK(price.is_cuda(), "price must be a CUDA tensor");
    TORCH_CHECK(discount.is_cuda(), "discount must be a CUDA tensor");
    TORCH_CHECK(nation.scalar_type() == torch::kInt64, "nation must be int64");
    TORCH_CHECK(price.scalar_type() == torch::kFloat64, "price must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(nation.numel() == price.numel(), "nation and price length mismatch");
    TORCH_CHECK(price.numel() == discount.numel(), "price and discount length mismatch");

    nation = nation.contiguous();
    price = price.contiguous();
    discount = discount.contiguous();

    auto out = torch::zeros({NUM_BINS}, price.options());
    int64_t n = price.numel();
    if (n == 0) {
        return out;
    }

    int blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    q5_agg25_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        nation.data_ptr<int64_t>(),
        price.data_ptr<double>(),
        discount.data_ptr<double>(),
        out.data_ptr<double>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q5_agg25_launcher", &q5_agg25_launcher, "TPC-H Q5 fixed-nation revenue aggregation (CUDA)");
}
'''


_EXT: Any | None = None


def _load_cuda() -> Any:
    """Compile the small CUDA extension lazily on each worker; only kernels/launchers are cached."""
    tmpdir = tempfile.mkdtemp(prefix="q5_cuda_")
    cu_path = os.path.join(tmpdir, "_q5_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q5_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--expt-relaxed-constexpr"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> Any:
    """Return the lazily compiled CUDA extension; no query data or results are cached."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _empty_result() -> cudf.DataFrame:
    """Create an empty result frame on the host/GPU with the exact query output schema."""
    return cudf.DataFrame(
        {
            "n_name": cudf.Series([], dtype="str"),
            "revenue": cudf.Series([], dtype="float64"),
        }
    )


def _process_partition_orders(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    """
    Partition cuDF stage: normalize order dates to int32 epoch days and filter the partition.

    This avoids materializing unneeded order rows before distributed joins.  It runs inside
    dask ``map_partitions`` on each eager cuDF partition and returns only join keys.
    """
    o_order_day = (df_part["o_orderdate"].astype("int64") // 86400).astype("int32")
    keep = (o_order_day >= start_day) & (o_order_day < end_day)
    return df_part.loc[keep, ["o_orderkey", "o_custkey"]]


def _launch_q5_agg25(
    s_nationkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor stage: launch one fused CUDA pass over joined rows.

    The kernel computes ``extendedprice * (1 - discount)`` in registers and accumulates
    into the fixed TPC-H nation-key domain [0, 24] using warp-private shared-memory bins,
    then emits one global atomic per block/bin instead of building torch ``unique`` state.
    """
    return _get_ext().q5_agg25_launcher(s_nationkey, l_extendedprice, l_discount)


def _query_core_agg(
    s_nationkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pure tensor/CUDA core for partition-local revenue aggregation.

    Inputs are 1D CUDA tensors prepared from a cuDF partition.  The CUDA hot path fuses
    projection and aggregation into a single scan and returns all 25 nation-key bins.
    """
    sums = _launch_q5_agg25(s_nationkey, l_extendedprice, l_discount)
    keys = torch.arange(25, dtype=torch.int64, device=sums.device)
    return keys, sums


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF -> tensor -> CUDA stage for final joined rows.

    Dask supplies each eager cuDF partition after relational joins.  Columns are converted
    to CUDA tensors without host copies, then a fused CUDA kernel computes fixed-bin
    revenue partials.  The small 25-row partial is returned to dask-cuDF for global reduce.
    """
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
        Full TPC-H Q5-style plan.  Small ``region`` and ``nation`` tables are computed
        eagerly because they contain only a few rows.  Their region predicate is used to
        semi-filter ``customer`` and ``supplier`` before large joins, which is valid because
        the final predicate requires ``c_nationkey = s_nationkey`` and supplier nation to be
        in the selected region.  Orders are date-filtered per dask-cuDF partition after
        converting datetime64[s] to int32 epoch days.

        Large joins remain lazy in dask-cuDF.  After the final join/equality predicate,
        each partition is converted to GPU tensors and aggregated by a hand-written CUDA
        kernel.  The CUDA hot path performs one fused scan for projection plus aggregation
        into the fixed 25-nation TPC-H key domain, replacing the reference torch
        ``unique``/``scatter_add`` sequence and avoiding large temporary tensors.  Only tiny
        25-row partials are globally reduced before the final join to nation names.

    Params:
        region_name (str): Region name predicate, default 'ASIA'.
        start_date (str): Inclusive order date lower bound.
        end_date (str): Exclusive order date upper bound.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    region_small = tables["region"][["r_regionkey", "r_name"]].compute()
    region_filtered = region_small[region_small["r_name"] == region_name]
    if len(region_filtered) == 0:
        return _empty_result()

    region_keys = [
        int(x) for x in region_filtered["r_regionkey"].to_pandas().tolist()
    ]

    nation_small = tables["nation"][["n_nationkey", "n_regionkey", "n_name"]].compute()
    nation_names = nation_small[
        nation_small["n_regionkey"].isin(region_keys)
    ][["n_nationkey", "n_name"]]
    if len(nation_names) == 0:
        return _empty_result()

    nation_keys = [
        int(x) for x in nation_names["n_nationkey"].to_pandas().tolist()
    ]

    df_customer = tables["customer"][["c_custkey", "c_nationkey"]]
    df_customer_filtered = df_customer[df_customer["c_nationkey"].isin(nation_keys)]

    df_supplier = tables["supplier"][["s_suppkey", "s_nationkey"]]
    df_supplier_filtered = df_supplier[df_supplier["s_nationkey"].isin(nation_keys)]

    df_orders = tables["orders"][["o_orderkey", "o_custkey", "o_orderdate"]]
    meta_orders = cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(dtype="int64"),
            "o_custkey": cudf.Series(dtype="int64"),
        }
    )
    df_orders_filtered = df_orders.map_partitions(
        _process_partition_orders,
        start_day,
        end_day,
        meta=meta_orders,
    )

    df_order_customer = df_orders_filtered.merge(
        df_customer_filtered,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "c_nationkey"]]

    df_lineitem = tables["lineitem"][
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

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

    meta_partials = cudf.DataFrame(
        {
            "n_nationkey": cudf.Series(dtype="int64"),
            "revenue_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = df_joined.map_partitions(
        _process_partition_agg,
        meta=meta_partials,
    )

    revenue_by_nation = (
        partials.groupby("n_nationkey")["revenue_sum"]
        .sum()
        .compute()
        .reset_index()
        .rename(columns={"revenue_sum": "revenue"})
    )
    revenue_by_nation = revenue_by_nation[revenue_by_nation["revenue"] != 0.0]

    result = nation_names.merge(
        revenue_by_nation,
        on="n_nationkey",
        how="inner",
    )[["n_name", "revenue"]]

    return result.sort_values("revenue", ascending=False).reset_index(drop=True)
