import os
import tempfile
import importlib.util
import linecache
import types

import torch
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _project_day_kernel(
    order_day_ptr,
    price_ptr,
    discount_ptr,
    cost_ptr,
    quantity_ptr,
    year_out_ptr,
    amount_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    day = tl.load(order_day_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    cost = tl.load(cost_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    year = tl.full((BLOCK_SIZE,), 1992, tl.int32)
    year = tl.where(day >= 8401, 1993, year)
    year = tl.where(day >= 8766, 1994, year)
    year = tl.where(day >= 9131, 1995, year)
    year = tl.where(day >= 9496, 1996, year)
    year = tl.where(day >= 9862, 1997, year)
    year = tl.where(day >= 10227, 1998, year)

    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    amount = price * (one - discount) - cost * quantity

    tl.store(year_out_ptr + offs, year, mask=mask)
    tl.store(amount_out_ptr + offs, amount, mask=mask)


@triton.jit
def _agg_profit_by_nation_year_kernel(
    order_sec_ptr,
    nationkey_ptr,
    price_ptr,
    discount_ptr,
    cost_ptr,
    quantity_ptr,
    sum_ptr,
    cnt_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    sec = tl.load(order_sec_ptr + offs, mask=mask, other=0)
    nation = tl.load(nationkey_ptr + offs, mask=mask, other=-1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    cost = tl.load(cost_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # Exact for TPC-H orders date domain.  Compare datetime64[s] epoch seconds
    # directly, avoiding a cuDF day conversion pass and Gregorian integer divs.
    year_idx = tl.full((BLOCK_SIZE,), 0, tl.int64)
    year_idx = tl.where(sec >= 725846400, 1, year_idx)   # 1993-01-01
    year_idx = tl.where(sec >= 757382400, 2, year_idx)   # 1994-01-01
    year_idx = tl.where(sec >= 788918400, 3, year_idx)   # 1995-01-01
    year_idx = tl.where(sec >= 820454400, 4, year_idx)   # 1996-01-01
    year_idx = tl.where(sec >= 852076800, 5, year_idx)   # 1997-01-01
    year_idx = tl.where(sec >= 883612800, 6, year_idx)   # 1998-01-01

    valid = mask & (nation >= 0) & (nation < 25)
    group = nation.to(tl.int64) * 7 + year_idx
    group = tl.where(valid, group, 0)

    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    amount = price * (one - discount) - cost * quantity

    tl.atomic_add(sum_ptr + group, amount, sem="relaxed", mask=valid)
    tl.atomic_add(
        cnt_ptr + group,
        tl.full((BLOCK_SIZE,), 1, tl.int64),
        sem="relaxed",
        mask=valid,
    )
'''


_KERNEL_MODULE: types.ModuleType | None = None


def _load_kernels() -> types.ModuleType:
    """Write Triton JIT code to a real file and import it lazily on each worker."""
    tmpdir = tempfile.mkdtemp(prefix="q9_triton_")
    path = os.path.join(tmpdir, "_q9_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q9_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to import Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> types.ModuleType:
    """Return lazily loaded Triton kernels; only compiled handles are cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _query_core_agg(
    order_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor public core. A Triton kernel fuses TPC-H order-year projection and
    float64 profit computation into one coalesced pass, avoiding the reference's
    chain of Torch temporaries.
    """
    n = int(order_day.numel())
    o_year = torch.empty((n,), dtype=torch.int32, device=order_day.device)
    amount = torch.empty((n,), dtype=torch.float64, device=l_extendedprice.device)
    if n == 0:
        return o_year, amount

    block_size = 1024
    grid = ((n + block_size - 1) // block_size,)
    _get_kernels()._project_day_kernel[grid](
        order_day,
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        o_year,
        amount,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return o_year, amount


def _query_core_agg_groups(
    order_sec: torch.Tensor,
    nationkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor partition reducer. Instead of materializing one output row per
    joined input row and then invoking a cuDF groupby, one Triton kernel projects
    year/profit and atomically accumulates the fixed 25 nations × 7 years groups.
    """
    out_sum = torch.zeros((175,), dtype=torch.float64, device=l_extendedprice.device)
    out_cnt = torch.zeros((175,), dtype=torch.int64, device=l_extendedprice.device)
    n = int(l_extendedprice.numel())
    if n == 0:
        return out_sum, out_cnt

    block_size = 256
    grid = ((n + block_size - 1) // block_size,)
    _get_kernels()._agg_profit_by_nation_year_kernel[grid](
        order_sec,
        nationkey,
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        out_sum,
        out_cnt,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return out_sum, out_cnt


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Eager partition cuDF stage. Joined partition columns are converted to GPU
    tensors, then Triton performs the fixed-cardinality nation/year aggregation
    directly. The partition returns at most 175 rows, greatly reducing temporary
    row materialization and per-partition cuDF groupby work.
    """
    if df_part.shape[0] == 0:
        return cudf.DataFrame(
            {
                "nationkey": cudf.Series(dtype="int64"),
                "o_year": cudf.Series(dtype="int32"),
                "sum_profit": cudf.Series(dtype="float64"),
                "cnt": cudf.Series(dtype="int64"),
            }
        )

    sum_t, cnt_t = _query_core_agg_groups(
        torch.as_tensor(df_part["o_orderdate"].astype("int64").to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["s_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
    )

    idx = torch.arange(175, dtype=torch.int64, device=sum_t.device)
    nationkey_t = idx // 7
    o_year_t = (idx % 7).to(torch.int32) + 1992

    return cudf.DataFrame(
        {
            "nationkey": cudf.Series(nationkey_t),
            "o_year": cudf.Series(o_year_t),
            "sum_profit": cudf.Series(sum_t),
            "cnt": cudf.Series(cnt_t),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    part_name_substr: str = "green",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            nation,
            o_year,
            sum(amount) AS sum_profit
        FROM (
            SELECT
                n_name AS nation,
                extract(year FROM o_orderdate) AS o_year,
                l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
            FROM
                part,
                supplier,
                lineitem,
                partsupp,
                orders,
                nation
            WHERE
                s_suppkey = l_suppkey
                AND ps_suppkey = l_suppkey
                AND ps_partkey = l_partkey
                AND p_partkey = l_partkey
                AND o_orderkey = l_orderkey
                AND s_nationkey = n_nationkey
                AND p_name LIKE '%green%') AS profit
        GROUP BY
            nation,
            o_year
        ORDER BY
            nation,
            o_year DESC;

    Description:
        Lazy dask-cuDF filters part names, first reduces partsupp with the part
        predicate, then joins the filtered supplier/part pairs to lineitem,
        supplier, and orders. Each eager partition runs a Triton fixed-group
        aggregation over GPU tensors for nation/year profit, so only tiny partial
        aggregates flow into the final dask-cuDF reduce. The nation-name join is
        deferred until after the final 175-row aggregate.

    Params:
        part_name_substr (str): substring literal from p_name LIKE '%green%'.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    df_part_filtered = df_part[
        df_part["p_name"].str.contains(part_name_substr, regex=False)
    ][["p_partkey"]]

    df_partsupp_pruned = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    ]

    df_partsupp_filtered = df_partsupp_pruned.merge(
        df_part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_supplycost"]]

    df_lineitem_pruned = df_lineitem[
        [
            "l_orderkey",
            "l_partkey",
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
        ]
    ]

    df_supplier_pruned = df_supplier[
        ["s_suppkey", "s_nationkey"]
    ]

    df_orders_pruned = df_orders[
        ["o_orderkey", "o_orderdate"]
    ]

    joined = df_lineitem_pruned.merge(
        df_partsupp_filtered,
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )

    joined = joined.merge(
        df_supplier_pruned,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )

    joined = joined.merge(
        df_orders_pruned,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )[
        [
            "s_nationkey",
            "o_orderdate",
            "l_extendedprice",
            "l_discount",
            "ps_supplycost",
            "l_quantity",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "nationkey": cudf.Series(dtype="int64"),
            "o_year": cudf.Series(dtype="int32"),
            "sum_profit": cudf.Series(dtype="float64"),
            "cnt": cudf.Series(dtype="int64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        meta=meta,
    )

    final_ddf = (
        partials.groupby(["nationkey", "o_year"])
        .agg({"sum_profit": "sum", "cnt": "sum"})
        .reset_index()
    )

    agg = final_ddf.compute()
    agg = agg[agg["cnt"] > 0]

    if agg.shape[0] == 0:
        return cudf.DataFrame(
            {
                "nation": cudf.Series(dtype="object"),
                "o_year": cudf.Series(dtype="int32"),
                "sum_profit": cudf.Series(dtype="float64"),
            }
        )

    nation = df_nation[["n_nationkey", "n_name"]].compute()
    out = agg.merge(
        nation,
        left_on="nationkey",
        right_on="n_nationkey",
        how="inner",
    )

    out = out.rename(columns={"n_name": "nation"})[
        ["nation", "o_year", "sum_profit"]
    ]

    out = out.sort_values(
        ["nation", "o_year"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return out
