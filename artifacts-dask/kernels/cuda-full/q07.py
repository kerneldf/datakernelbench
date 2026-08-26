import os
import tempfile
from typing import Optional

import cudf
import dask_cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load


_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

#define BLOCK_SIZE 1024
#define MAX_GROUPS 256

__global__ void q7_bilateral_agg_kernel(
    const int64_t* __restrict__ s_nationkey,
    const int64_t* __restrict__ c_nationkey,
    const int32_t* __restrict__ ship_day,
    const int32_t* __restrict__ l_year,
    const double* __restrict__ extendedprice,
    const double* __restrict__ discount,
    int64_t nation1_id,
    int64_t nation2_id,
    int32_t start_day,
    int32_t end_day,
    int32_t base_year,
    int32_t n_years,
    double* __restrict__ out_sums,
    int64_t* __restrict__ out_counts,
    int64_t n_rows
) {
    __shared__ double vals[BLOCK_SIZE];
    __shared__ int64_t cnts[BLOCK_SIZE];
    __shared__ int gids[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    const int group_count = 2 * n_years;

    int gid = -1;
    double rev = 0.0;

    if (idx < n_rows) {
        const int64_t sn = s_nationkey[idx];
        const int64_t cn = c_nationkey[idx];
        const int32_t sd = ship_day[idx];

        int pair = -1;
        if ((sn == nation1_id) && (cn == nation2_id)) {
            pair = 0;
        } else if ((sn == nation2_id) && (cn == nation1_id)) {
            pair = 1;
        }

        if ((pair >= 0) && (sd >= start_day) && (sd <= end_day)) {
            const int32_t yr = l_year[idx];
            const int32_t yidx = yr - base_year;
            if ((yidx >= 0) && (yidx < n_years)) {
                gid = pair * n_years + yidx;
                const double disc = discount[idx];
                const double price = extendedprice[idx];
                rev = price * (1.0 - disc);
            }
        }
    }

    gids[tid] = gid;
    __syncthreads();

    for (int g = 0; g < group_count; ++g) {
        vals[tid] = (gid == g) ? rev : 0.0;
        cnts[tid] = (gid == g) ? 1LL : 0LL;
        __syncthreads();

        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                vals[tid] += vals[tid + stride];
                cnts[tid] += cnts[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            if (cnts[0] != 0LL) {
                atomicAdd(&out_sums[g], vals[0]);
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(&out_counts[g]),
                    static_cast<unsigned long long>(cnts[0])
                );
            }
        }
        __syncthreads();
    }
}

std::vector<torch::Tensor> q7_launcher(
    torch::Tensor s_nationkey,
    torch::Tensor c_nationkey,
    torch::Tensor ship_day,
    torch::Tensor l_year,
    torch::Tensor extendedprice,
    torch::Tensor discount,
    int64_t nation1_id,
    int64_t nation2_id,
    int32_t start_day,
    int32_t end_day,
    int32_t base_year,
    int32_t n_years
) {
    TORCH_CHECK(s_nationkey.is_cuda(), "s_nationkey must be CUDA");
    TORCH_CHECK(c_nationkey.is_cuda(), "c_nationkey must be CUDA");
    TORCH_CHECK(ship_day.is_cuda(), "ship_day must be CUDA");
    TORCH_CHECK(l_year.is_cuda(), "l_year must be CUDA");
    TORCH_CHECK(extendedprice.is_cuda(), "extendedprice must be CUDA");
    TORCH_CHECK(discount.is_cuda(), "discount must be CUDA");

    TORCH_CHECK(s_nationkey.scalar_type() == torch::kInt64, "s_nationkey must be int64");
    TORCH_CHECK(c_nationkey.scalar_type() == torch::kInt64, "c_nationkey must be int64");
    TORCH_CHECK(ship_day.scalar_type() == torch::kInt32, "ship_day must be int32");
    TORCH_CHECK(l_year.scalar_type() == torch::kInt32, "l_year must be int32");
    TORCH_CHECK(extendedprice.scalar_type() == torch::kFloat64, "extendedprice must be float64");
    TORCH_CHECK(discount.scalar_type() == torch::kFloat64, "discount must be float64");
    TORCH_CHECK(n_years >= 0, "n_years must be non-negative");
    TORCH_CHECK(2 * n_years <= MAX_GROUPS, "date range spans too many years for fixed CUDA aggregation");

    s_nationkey = s_nationkey.contiguous();
    c_nationkey = c_nationkey.contiguous();
    ship_day = ship_day.contiguous();
    l_year = l_year.contiguous();
    extendedprice = extendedprice.contiguous();
    discount = discount.contiguous();

    const int64_t n_rows = s_nationkey.numel();
    TORCH_CHECK(c_nationkey.numel() == n_rows, "c_nationkey length mismatch");
    TORCH_CHECK(ship_day.numel() == n_rows, "ship_day length mismatch");
    TORCH_CHECK(l_year.numel() == n_rows, "l_year length mismatch");
    TORCH_CHECK(extendedprice.numel() == n_rows, "extendedprice length mismatch");
    TORCH_CHECK(discount.numel() == n_rows, "discount length mismatch");

    const int64_t group_count = static_cast<int64_t>(2) * static_cast<int64_t>(n_years);
    auto sums = torch::zeros({group_count}, extendedprice.options().dtype(torch::kFloat64));
    auto counts = torch::zeros({group_count}, s_nationkey.options().dtype(torch::kInt64));

    if ((n_rows > 0) && (group_count > 0)) {
        const int blocks = static_cast<int>((n_rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        q7_bilateral_agg_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            s_nationkey.data_ptr<int64_t>(),
            c_nationkey.data_ptr<int64_t>(),
            ship_day.data_ptr<int32_t>(),
            l_year.data_ptr<int32_t>(),
            extendedprice.data_ptr<double>(),
            discount.data_ptr<double>(),
            nation1_id,
            nation2_id,
            start_day,
            end_day,
            base_year,
            n_years,
            sums.data_ptr<double>(),
            counts.data_ptr<int64_t>(),
            n_rows
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {sums, counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q7_launcher", &q7_launcher, "TPC-H Q7 fixed-group bilateral revenue aggregation (CUDA)");
}
'''


_EXT: Optional[object] = None


def _load_cuda() -> object:
    """Compile the CUDA extension lazily on each worker; no query data is cached."""
    tmpdir = tempfile.mkdtemp(prefix="q7_cuda_")
    cu_path = os.path.join(tmpdir, "_q7_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_SOURCE)

    return load(
        name="q7_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90"],
        with_cuda=True,
        build_directory=build_dir,
        verbose=False,
    )


def _get_ext() -> object:
    """Return the lazily compiled CUDA extension; only compiled code is kept globally."""
    global _EXT
    if _EXT is None:
        _EXT = _load_cuda()
    return _EXT


def _empty_partial() -> cudf.DataFrame:
    """Create an empty partition-level aggregate frame with validator-visible dtypes."""
    return cudf.DataFrame(
        {
            "pair_code": cudf.Series([], dtype="int8"),
            "l_year": cudf.Series([], dtype="int32"),
            "revenue_sum": cudf.Series([], dtype="float64"),
        }
    )


def _empty_result() -> cudf.DataFrame:
    """Create the empty final SQL result with the required column order and dtypes."""
    return cudf.DataFrame(
        {
            "supp_nation": cudf.Series([], dtype="object"),
            "cust_nation": cudf.Series([], dtype="object"),
            "l_year": cudf.Series([], dtype="int32"),
            "revenue": cudf.Series([], dtype="float64"),
        }
    )


def _query_core_main(
    s_nationkey: torch.Tensor,
    c_nationkey: torch.Tensor,
    ship_day: torch.Tensor,
    l_year: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    nation1_id: int,
    nation2_id: int,
    start_day: int,
    end_day: int,
    base_year: int,
    n_years: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor level: launch one CUDA kernel that fuses direction/date filtering,
    revenue projection, and fixed small-group aggregation. This avoids Torch
    boolean-mask materialization, unique, inverse indices, and scatter temporaries.
    """
    ext = _get_ext()
    sums, counts = ext.q7_launcher(
        s_nationkey,
        c_nationkey,
        ship_day,
        l_year,
        l_extendedprice,
        l_discount,
        int(nation1_id),
        int(nation2_id),
        int(start_day),
        int(end_day),
        int(base_year),
        int(n_years),
    )
    return sums, counts


def _process_partition_main(
    df_part: cudf.DataFrame,
    nation1_id: int,
    nation2_id: int,
    start_day: int,
    end_day: int,
    base_year: int,
    n_years: int,
) -> cudf.DataFrame:
    """
    Partition cuDF level: convert one joined cuDF partition to CUDA-backed Torch
    tensors, run the fused CUDA aggregate, and return only non-empty local groups.
    The output is tiny, so dask-cuDF can perform the final global reduction cheaply.
    """
    if len(df_part) == 0 or n_years <= 0:
        return _empty_partial()

    ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")
    l_year = df_part["l_shipdate"].dt.year.astype("int32")

    sums, counts = _query_core_main(
        torch.as_tensor(df_part["s_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["c_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(l_year.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        nation1_id,
        nation2_id,
        start_day,
        end_day,
        base_year,
        n_years,
    )

    if sums.numel() == 0:
        return _empty_partial()

    idx = torch.arange(sums.numel(), device=sums.device, dtype=torch.int64)
    pair_code = (idx // int(n_years)).to(torch.int8)
    year = (idx - (idx // int(n_years)) * int(n_years) + int(base_year)).to(torch.int32)

    out = cudf.DataFrame(
        {
            "pair_code": cudf.Series(pair_code),
            "l_year": cudf.Series(year),
            "revenue_sum": cudf.Series(sums),
            "row_count": cudf.Series(counts),
        }
    )
    out = out[out["row_count"] > 0]
    return out[["pair_code", "l_year", "revenue_sum"]]


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    nation1: str = "FRANCE",
    nation2: str = "GERMANY",
    start_date: str = "1995-01-01",
    end_date: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            supp_nation,
            cust_nation,
            l_year,
            sum(volume) AS revenue
        FROM (
            SELECT
                n1.n_name AS supp_nation,
                n2.n_name AS cust_nation,
                extract(year FROM l_shipdate) AS l_year,
                l_extendedprice * (1 - l_discount) AS volume
            FROM
                supplier,
                lineitem,
                orders,
                customer,
                nation n1,
                nation n2
            WHERE
                s_suppkey = l_suppkey
                AND o_orderkey = l_orderkey
                AND c_custkey = o_custkey
                AND s_nationkey = n1.n_nationkey
                AND c_nationkey = n2.n_nationkey
                AND ((n1.n_name = 'FRANCE' AND n2.n_name = 'GERMANY')
                    OR (n1.n_name = 'GERMANY' AND n2.n_name = 'FRANCE'))
                AND l_shipdate BETWEEN CAST('1995-01-01' AS date)
                    AND CAST('1996-12-31' AS date)
        ) AS shipping
        GROUP BY
            supp_nation,
            cust_nation,
            l_year
        ORDER BY
            supp_nation,
            cust_nation,
            l_year;

    Description:
        dask-cuDF orchestrates the query lazily. The small nation table is
        materialized only to resolve the two nation keys. The large join pipeline is
        rewritten to reduce intermediate size: orders are first restricted through
        the two-nation customer table, and lineitem is restricted by date and the
        two-nation supplier table before the final orderkey join. Each resulting
        partition is then converted from cuDF columns to CUDA Torch tensors. A
        handwritten CUDA kernel performs one fused pass over the partition:
        direction/date predicate, revenue projection, and small fixed
        pair/year aggregation with block reductions and one global atomic per
        block/group. This replaces Torch mask/unique/scatter temporaries in the hot
        path while preserving the same final dask-cuDF reduction and SQL output.

    Params:
        nation1 (str): first nation literal, default 'FRANCE'.
        nation2 (str): second nation literal, default 'GERMANY'.
        start_date (str): inclusive lower ship-date bound.
        end_date (str): inclusive upper ship-date bound.
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    start_day = int(start_ts.value // (86400 * 1_000_000_000))
    end_day = int(end_ts.value // (86400 * 1_000_000_000))

    if end_day < start_day:
        return _empty_result()

    base_year = int(start_ts.year)
    end_year = int(end_ts.year)
    n_years = int(end_year - base_year + 1)

    df_nation = tables["nation"][["n_nationkey", "n_name"]]
    nation_rows = df_nation[df_nation["n_name"].isin([nation1, nation2])].compute()
    nation_pdf = nation_rows.to_pandas()

    nation1_matches = nation_pdf.loc[nation_pdf["n_name"] == nation1, "n_nationkey"]
    nation2_matches = nation_pdf.loc[nation_pdf["n_name"] == nation2, "n_nationkey"]

    if nation1_matches.empty or nation2_matches.empty:
        return _empty_result()

    nation1_id = int(nation1_matches.iloc[0])
    nation2_id = int(nation2_matches.iloc[0])
    nation_ids = [nation1_id, nation2_id]

    df_customer = tables["customer"][["c_custkey", "c_nationkey"]]
    df_customer = df_customer[df_customer["c_nationkey"].isin(nation_ids)]

    df_orders = tables["orders"][["o_orderkey", "o_custkey"]]
    orders_cust = df_orders.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "c_nationkey"]]

    df_supplier = tables["supplier"][["s_suppkey", "s_nationkey"]]
    df_supplier = df_supplier[df_supplier["s_nationkey"].isin(nation_ids)]

    df_lineitem = tables["lineitem"][
        [
            "l_orderkey",
            "l_suppkey",
            "l_shipdate",
            "l_extendedprice",
            "l_discount",
        ]
    ]
    df_lineitem = df_lineitem[
        (df_lineitem["l_shipdate"] >= start_ts)
        & (df_lineitem["l_shipdate"] <= end_ts)
    ]

    line_supp = df_lineitem.merge(
        df_supplier,
        left_on="l_suppkey",
        right_on="s_suppkey",
    )[
        [
            "l_orderkey",
            "s_nationkey",
            "l_shipdate",
            "l_extendedprice",
            "l_discount",
        ]
    ]

    joined = line_supp.merge(
        orders_cust,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[
        [
            "s_nationkey",
            "c_nationkey",
            "l_shipdate",
            "l_extendedprice",
            "l_discount",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "pair_code": cudf.Series([], dtype="int8"),
            "l_year": cudf.Series([], dtype="int32"),
            "revenue_sum": cudf.Series([], dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_main,
        nation1_id,
        nation2_id,
        start_day,
        end_day,
        base_year,
        n_years,
        meta=meta,
    )

    reduced = (
        partials.groupby(["pair_code", "l_year"])["revenue_sum"]
        .sum()
        .compute()
        .reset_index()
        .rename(columns={"revenue_sum": "revenue"})
    )

    if reduced.shape[0] == 0:
        return _empty_result()

    out_pdf = reduced.to_pandas()
    out_pdf["supp_nation"] = out_pdf["pair_code"].apply(
        lambda pair_code: nation1 if int(pair_code) == 0 else nation2
    )
    out_pdf["cust_nation"] = out_pdf["pair_code"].apply(
        lambda pair_code: nation2 if int(pair_code) == 0 else nation1
    )

    out_pdf = out_pdf[
        ["supp_nation", "cust_nation", "l_year", "revenue"]
    ].sort_values(
        ["supp_nation", "cust_nation", "l_year"]
    ).reset_index(drop=True)

    return cudf.from_pandas(out_pdf)
