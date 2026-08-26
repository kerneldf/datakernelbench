import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q7_agg_kernel(
    s_nationkey_ptr,
    c_nationkey_ptr,
    l_year_ptr,
    price_ptr,
    discount_ptr,
    sum_out_ptr,
    count_out_ptr,
    n_elements,
    nation1_id,
    nation2_id,
    base_year,
    BLOCK_SIZE: tl.constexpr,
    NUM_YEARS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    s_nat = tl.load(s_nationkey_ptr + offs, mask=mask, other=-1)
    c_nat = tl.load(c_nationkey_ptr + offs, mask=mask, other=-1)
    yr = tl.load(l_year_ptr + offs, mask=mask, other=base_year - 9999)

    dir12 = mask & (s_nat == nation1_id) & (c_nat == nation2_id)

    # Match torch.where(dir12, 0, 1) semantics when nation1_id == nation2_id:
    # rows satisfying both directions must be assigned only to pair_code 0.
    dir21_raw = mask & (s_nat == nation2_id) & (c_nat == nation1_id)
    not_same_direction = (s_nat != nation1_id) | (c_nat != nation2_id)
    dir21 = dir21_raw & not_same_direction

    keep_any = dir12 | dir21

    price = tl.load(price_ptr + offs, mask=keep_any, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep_any, other=0.0)

    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    zero = tl.full((BLOCK_SIZE,), 0.0, tl.float64)
    volume = price * (one - discount)

    for yoff in tl.static_range(0, NUM_YEARS):
        yval = base_year + yoff

        k12 = dir12 & (yr == yval)
        v12 = tl.sum(tl.where(k12, volume, zero))
        c12 = tl.sum(tl.where(k12, one, zero))
        tl.atomic_add(sum_out_ptr + yoff, v12, sem="relaxed")
        tl.atomic_add(count_out_ptr + yoff, c12, sem="relaxed")

        k21 = dir21 & (yr == yval)
        v21 = tl.sum(tl.where(k21, volume, zero))
        c21 = tl.sum(tl.where(k21, one, zero))
        tl.atomic_add(sum_out_ptr + NUM_YEARS + yoff, v21, sem="relaxed")
        tl.atomic_add(count_out_ptr + NUM_YEARS + yoff, c21, sem="relaxed")
'''


_KERNEL_MODULE: Any | None = None


def _load_kernels() -> Any:
    """Write Triton JIT code to a real Python file and import it lazily on each worker."""
    tmpdir = tempfile.mkdtemp(prefix="q7_triton_")
    path = os.path.join(tmpdir, "_q7_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q7_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton Q7 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    """Return the lazily-loaded Triton kernel module; only compiled kernels are cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _empty_result() -> cudf.DataFrame:
    """Construct the required empty cuDF result with the SQL output schema."""
    return cudf.DataFrame(
        {
            "supp_nation": cudf.Series([], dtype="object"),
            "cust_nation": cudf.Series([], dtype="object"),
            "l_year": cudf.Series([], dtype="int32"),
            "revenue": cudf.Series([], dtype="float64"),
        }
    )


def _launch_q7_agg(
    s_nationkey: torch.Tensor,
    c_nationkey: torch.Tensor,
    l_year: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    nation1_id: int,
    nation2_id: int,
    base_year: int,
    num_years: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor launcher for the fused Triton partition aggregation.

    The Triton kernel scans the joined partition once, evaluates the two bilateral
    nation-direction predicates in registers, conditionally loads price/discount, and
    atomically reduces into the fixed small set of direction/year bins. This replaces
    Torch boolean materialization, compaction, unique, inverse-index creation, and
    scatter-add with a single memory-coalesced fused pass.
    """
    n = int(s_nationkey.numel())
    out_size = 2 * int(num_years)
    sums = torch.zeros(out_size, dtype=torch.float64, device=s_nationkey.device)
    counts = torch.zeros(out_size, dtype=torch.float64, device=s_nationkey.device)

    if n == 0 or out_size == 0:
        return sums, counts

    block_size = 2048
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._q7_agg_kernel[grid](
        s_nationkey,
        c_nationkey,
        l_year,
        l_extendedprice,
        l_discount,
        sums,
        counts,
        n,
        int(nation1_id),
        int(nation2_id),
        int(base_year),
        BLOCK_SIZE=block_size,
        NUM_YEARS=int(num_years),
    )
    return sums, counts


def _query_core_main(
    s_nationkey: torch.Tensor,
    c_nationkey: torch.Tensor,
    l_year: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    nation1_id: int,
    nation2_id: int,
    base_year: int,
    num_years: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pure tensor/Triton core for one joined partition.

    Inputs are 1D CUDA tensors prepared from a cuDF partition. The hot scan and
    aggregation run in Triton; only the tiny 2*num_years result vector is compacted
    with Torch before returning to cuDF.
    """
    sums, counts = _launch_q7_agg(
        s_nationkey,
        c_nationkey,
        l_year,
        l_extendedprice,
        l_discount,
        nation1_id,
        nation2_id,
        base_year,
        num_years,
    )

    present_idx = torch.nonzero(counts > 0.0, as_tuple=False).reshape(-1)
    if int(present_idx.numel()) == 0:
        empty_i8 = torch.empty(0, dtype=torch.int8, device=sums.device)
        empty_i32 = torch.empty(0, dtype=torch.int32, device=sums.device)
        empty_f64 = torch.empty(0, dtype=torch.float64, device=sums.device)
        return empty_i8, empty_i32, empty_f64

    pair_code = (present_idx // int(num_years)).to(torch.int8)
    year = (int(base_year) + (present_idx % int(num_years))).to(torch.int32)
    revenue_sum = sums[present_idx].to(torch.float64)
    return pair_code, year, revenue_sum


def _process_partition_main(
    df_part: cudf.DataFrame,
    nation1_id: int,
    nation2_id: int,
    base_year: int,
    num_years: int,
) -> cudf.DataFrame:
    """
    Partition cuDF -> tensors -> fused Triton aggregation.

    Dask-cuDF performs the large joins lazily before this function. Here the eager
    cuDF partition computes only the year column, exposes columns as CUDA tensors,
    and calls the Triton core to produce a very small partial aggregate.
    """
    if len(df_part) == 0 or int(num_years) <= 0:
        return cudf.DataFrame(
            {
                "pair_code": cudf.Series([], dtype="int8"),
                "l_year": cudf.Series([], dtype="int32"),
                "revenue_sum": cudf.Series([], dtype="float64"),
            }
        )

    l_year = df_part["l_shipdate"].dt.year.astype("int32")

    pair_code, year, revenue_sum = _query_core_main(
        torch.as_tensor(df_part["s_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["c_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(l_year.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        nation1_id,
        nation2_id,
        base_year,
        num_years,
    )

    return cudf.DataFrame(
        {
            "pair_code": cudf.Series(pair_code),
            "l_year": cudf.Series(year),
            "revenue_sum": cudf.Series(revenue_sum),
        }
    )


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
        Implements TPC-H Q7 bilateral trade revenue. Dask-cuDF resolves the tiny
        nation lookup and performs lazy relational work, but the join order is
        rewritten to reduce intermediates: lineitem is date-filtered and joined to
        the two-nation supplier subset, while orders is joined to the two-nation
        customer subset, before the two reduced streams are joined. Each resulting
        partition is passed to a top-level map_partitions function. Inside the
        partition, cuDF exposes columns as CUDA tensors and a fused Triton kernel
        performs filter/project/aggregate in one pass into fixed direction/year bins,
        avoiding Torch unique/scatter temporaries. Dask-cuDF then performs only the
        final tiny global reduction and the small ordered result is materialized.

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
    if start_day > end_day:
        return _empty_result()

    base_year = int(start_ts.year)
    end_year = int(end_ts.year)
    num_years = int(end_year - base_year + 1)
    if num_years <= 0:
        return _empty_result()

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

    df_supplier = tables["supplier"][["s_suppkey", "s_nationkey"]]
    df_supplier = df_supplier[df_supplier["s_nationkey"].isin(nation_ids)]

    df_customer = tables["customer"][["c_custkey", "c_nationkey"]]
    df_customer = df_customer[df_customer["c_nationkey"].isin(nation_ids)]

    df_orders = tables["orders"][["o_orderkey", "o_custkey"]]
    df_order_cust = df_orders.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "c_nationkey"]]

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

    df_line_supp = df_lineitem.merge(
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

    joined = df_line_supp.merge(
        df_order_cust,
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
            "pair_code": cudf.Series(dtype="int8"),
            "l_year": cudf.Series(dtype="int32"),
            "revenue_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_main,
        nation1_id,
        nation2_id,
        base_year,
        num_years,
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
