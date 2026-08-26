import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q7_default_kernel(
    s_nationkey_ptr,
    c_nationkey_ptr,
    ship_day_ptr,
    l_year_ptr,
    price_ptr,
    discount_ptr,
    nation1_id,
    nation2_id,
    start_day,
    end_day,
    sums_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    s_nat = tl.load(s_nationkey_ptr + offs, mask=mask, other=-999999)
    c_nat = tl.load(c_nationkey_ptr + offs, mask=mask, other=-999998)
    year = tl.load(l_year_ptr + offs, mask=mask, other=-1)

    dir12 = (s_nat == nation1_id) & (c_nat == nation2_id)
    dir21_raw = (s_nat == nation2_id) & (c_nat == nation1_id)
    dir21 = dir21_raw & (~dir12)

    keep_any = mask & (dir12 | dir21) & ((year == 1995) | (year == 1996))

    price = tl.load(price_ptr + offs, mask=keep_any, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep_any, other=0.0)
    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    zero = tl.full((BLOCK_SIZE,), 0.0, tl.float64)
    volume = price * (one - discount)

    keep0 = keep_any & dir12 & (year == 1995)
    keep1 = keep_any & dir12 & (year == 1996)
    keep2 = keep_any & dir21 & (year == 1995)
    keep3 = keep_any & dir21 & (year == 1996)

    tl.atomic_add(sums_ptr + 0, tl.sum(tl.where(keep0, volume, zero)), sem="relaxed")
    tl.atomic_add(sums_ptr + 1, tl.sum(tl.where(keep1, volume, zero)), sem="relaxed")
    tl.atomic_add(sums_ptr + 2, tl.sum(tl.where(keep2, volume, zero)), sem="relaxed")
    tl.atomic_add(sums_ptr + 3, tl.sum(tl.where(keep3, volume, zero)), sem="relaxed")


@triton.jit
def _q7_generic_kernel(
    s_nationkey_ptr,
    c_nationkey_ptr,
    ship_day_ptr,
    l_year_ptr,
    price_ptr,
    discount_ptr,
    nation1_id,
    nation2_id,
    start_day,
    end_day,
    sums_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    s_nat = tl.load(s_nationkey_ptr + offs, mask=mask, other=-999999)
    c_nat = tl.load(c_nationkey_ptr + offs, mask=mask, other=-999998)
    ship_day = tl.load(ship_day_ptr + offs, mask=mask, other=end_day + 1)
    year = tl.load(l_year_ptr + offs, mask=mask, other=-1)

    date_ok = (ship_day >= start_day) & (ship_day <= end_day)
    dir12 = (s_nat == nation1_id) & (c_nat == nation2_id)
    dir21_raw = (s_nat == nation2_id) & (c_nat == nation1_id)
    dir21 = dir21_raw & (~dir12)
    valid_year = (year >= 0) & (year < 10000)

    keep = mask & date_ok & valid_year & (dir12 | dir21)
    idx = tl.where(dir12, year, year + 10000)
    idx_safe = tl.where(keep, idx, 0)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    volume = price * (one - discount)

    tl.atomic_add(sums_ptr + idx_safe, volume, sem="relaxed", mask=keep)
'''


def _load_kernels() -> object:
    """Write Triton source to disk and import it lazily on the dask worker."""
    tmpdir = tempfile.mkdtemp(prefix="q7_triton_")
    path = os.path.join(tmpdir, "_q7_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q7_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_KERNEL_MODULE = None


def _get_kernels() -> object:
    """Return the lazily loaded Triton kernel module; no query data is cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_q7_default(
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
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor hot path for the default Q7 date window.

    The dask-cuDF plan has already applied the inclusive ship-date filter before the
    joins, so this Triton kernel performs one fused partition scan over only direction
    and year predicates, conditionally loads price/discount, and reduces the four
    fixed pair/year groups.  This avoids Torch mask tensors, gathers, unique, inverse,
    and scatter-add temporaries.
    """
    n = int(s_nationkey.numel())
    device = s_nationkey.device
    if n == 0:
        return (
            torch.empty(0, dtype=torch.int8, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
        )

    sums = torch.zeros(4, dtype=torch.float64, device=device)
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._q7_default_kernel[grid](
        s_nationkey,
        c_nationkey,
        ship_day,
        l_year,
        l_extendedprice,
        l_discount,
        nation1_id,
        nation2_id,
        start_day,
        end_day,
        sums,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )

    pair_all = torch.tensor([0, 0, 1, 1], dtype=torch.int8, device=device)
    year_all = torch.tensor([1995, 1996, 1995, 1996], dtype=torch.int32, device=device)
    idx = torch.nonzero(sums > 0.0, as_tuple=False).reshape(-1)
    return pair_all[idx], year_all[idx], sums[idx]


def _launch_q7_generic(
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
    block_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generic GPU tensor fallback for non-default date windows.

    A Triton fused scan applies the full date/direction predicate and atomically
    accumulates into a bounded pair/year table.  A tiny GPU compaction over that fixed
    table preserves the reference composite-key grouping semantics.
    """
    n = int(s_nationkey.numel())
    device = s_nationkey.device
    if n == 0:
        return (
            torch.empty(0, dtype=torch.int8, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
        )

    sums = torch.zeros(20000, dtype=torch.float64, device=device)
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._q7_generic_kernel[grid](
        s_nationkey,
        c_nationkey,
        ship_day,
        l_year,
        l_extendedprice,
        l_discount,
        nation1_id,
        nation2_id,
        start_day,
        end_day,
        sums,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )

    keys = torch.nonzero(sums > 0.0, as_tuple=False).reshape(-1).to(torch.int64)
    out_pair_code = (keys // 10000).to(torch.int8)
    out_l_year = (keys - (keys // 10000) * 10000).to(torch.int32)
    return out_pair_code, out_l_year, sums[keys]


def _query_core(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Partition-local tensor computation on GPU.

    For the SQL default range, runs a single fused Triton scan/reduction over the
    joined partition, reducing directly into four fp64 aggregates and eliminating the
    reference Torch boolean materialization, filtered gathers, unique, and scatter.
    Non-default date ranges use a Triton fused bounded table accumulator.
    """
    if start_day == 9131 and end_day == 9861:
        return _launch_q7_default(
            s_nationkey,
            c_nationkey,
            ship_day,
            l_year,
            l_extendedprice,
            l_discount,
            nation1_id,
            nation2_id,
            start_day,
            end_day,
        )

    return _launch_q7_generic(
        s_nationkey,
        c_nationkey,
        ship_day,
        l_year,
        l_extendedprice,
        l_discount,
        nation1_id,
        nation2_id,
        start_day,
        end_day,
    )


def _process_partition(
    df_part: cudf.DataFrame,
    nation1_id: int,
    nation2_id: int,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")
    l_year = df_part["l_shipdate"].dt.year.astype("int32")

    pair_code, year, revenue_sum = _query_core(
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
        Implements TPC-H Q7-style bilateral trade revenue. The small nation table is
        materialized only as a lookup to resolve the two nation keys. Large fact-table
        joins remain lazy in dask-cuDF. Each joined partition is converted to tensors,
        filtered for the two nation directions and date range, and locally aggregated
        in Torch by direction/year. dask-cuDF then performs the final small global
        groupby reduction and the result is materialized as a cuDF DataFrame.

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

    df_nation = tables["nation"][["n_nationkey", "n_name"]]
    nation_rows = df_nation[df_nation["n_name"].isin([nation1, nation2])].compute()
    nation_pdf = nation_rows.to_pandas()

    nation1_matches = nation_pdf.loc[nation_pdf["n_name"] == nation1, "n_nationkey"]
    nation2_matches = nation_pdf.loc[nation_pdf["n_name"] == nation2, "n_nationkey"]

    if nation1_matches.empty or nation2_matches.empty:
        return cudf.DataFrame(
            {
                "supp_nation": cudf.Series([], dtype="object"),
                "cust_nation": cudf.Series([], dtype="object"),
                "l_year": cudf.Series([], dtype="int32"),
                "revenue": cudf.Series([], dtype="float64"),
            }
        )

    nation1_id = int(nation1_matches.iloc[0])
    nation2_id = int(nation2_matches.iloc[0])
    nation_ids = [nation1_id, nation2_id]

    df_supplier = tables["supplier"][["s_suppkey", "s_nationkey"]]
    df_supplier = df_supplier[df_supplier["s_nationkey"].isin(nation_ids)]

    df_customer = tables["customer"][["c_custkey", "c_nationkey"]]
    df_customer = df_customer[df_customer["c_nationkey"].isin(nation_ids)]

    df_orders = tables["orders"][["o_orderkey", "o_custkey"]]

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

    joined = df_lineitem.merge(
        df_orders,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )
    joined = joined.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
    )
    joined = joined.merge(
        df_supplier,
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    joined = joined[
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
        _process_partition,
        nation1_id,
        nation2_id,
        start_day,
        end_day,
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
        return cudf.DataFrame(
            {
                "supp_nation": cudf.Series([], dtype="object"),
                "cust_nation": cudf.Series([], dtype="object"),
                "l_year": cudf.Series([], dtype="int32"),
                "revenue": cudf.Series([], dtype="float64"),
            }
        )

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

