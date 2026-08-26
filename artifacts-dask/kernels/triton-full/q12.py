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
def _q12_count_kernel(
    shipmode_code_ptr,
    high_priority_ptr,
    high_out_ptr,
    low_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    code = tl.load(shipmode_code_ptr + offs, mask=mask, other=-1)
    high_flag = tl.load(high_priority_ptr + offs, mask=mask, other=0) != 0

    is_mode0 = mask & (code == 0)
    is_mode1 = mask & (code == 1)

    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    zero = tl.full((BLOCK_SIZE,), 0, tl.int64)

    high0 = tl.sum(tl.where(is_mode0 & high_flag, one, zero), axis=0)
    high1 = tl.sum(tl.where(is_mode1 & high_flag, one, zero), axis=0)
    low0 = tl.sum(tl.where(is_mode0 & (~high_flag), one, zero), axis=0)
    low1 = tl.sum(tl.where(is_mode1 & (~high_flag), one, zero), axis=0)

    tl.atomic_add(high_out_ptr + 0, high0, sem="relaxed")
    tl.atomic_add(high_out_ptr + 1, high1, sem="relaxed")
    tl.atomic_add(low_out_ptr + 0, low0, sem="relaxed")
    tl.atomic_add(low_out_ptr + 1, low1, sem="relaxed")
'''


_KERNEL_MODULE: Any | None = None


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q12_triton_")
    path = os.path.join(tmpdir, "_q12_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q12_kernels", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to create import specification for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    """Lazily load the on-disk Triton kernel module on each dask worker."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _query_core_count(
    shipmode_code: torch.Tensor,
    high_priority: torch.Tensor,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor level: one fused Triton scan over a joined partition.

    The kernel reads only compact int8 ship-mode codes and bool priority flags,
    performs the two fixed-group reductions in registers, and atomically adds four
    block-local counts. This replaces the reference torch mask construction plus
    scatter_add temporaries with a single coalesced pass over two narrow columns.
    """
    n = int(shipmode_code.numel())
    device = shipmode_code.device

    if n == 0:
        return (
            torch.empty((0,), dtype=torch.int8, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
        )

    high_counts = torch.zeros((2,), dtype=torch.int64, device=device)
    low_counts = torch.zeros((2,), dtype=torch.int64, device=device)

    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._q12_count_kernel[grid](
        shipmode_code,
        high_priority,
        high_counts,
        low_counts,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )

    codes = torch.arange(2, dtype=torch.int8, device=device)
    keep = (high_counts + low_counts) > 0
    return codes[keep], high_counts[keep], low_counts[keep]


def _process_partition_count(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF level: convert compact joined columns to tensors, then call Triton.

    Dask-cuDF has already applied date/string predicates, encoded l_shipmode as int8,
    encoded o_orderpriority as a bool high-priority flag, and performed the join.
    This function keeps partition work on the GPU and returns at most two partial
    aggregate rows for the final small dask reduction.
    """
    if len(df_part) == 0:
        return cudf.DataFrame(
            {
                "shipmode_code": cudf.Series([], dtype="int8"),
                "high_line_count": cudf.Series([], dtype="int64"),
                "low_line_count": cudf.Series([], dtype="int64"),
            }
        )

    shipmode_code_t = torch.as_tensor(
        df_part["shipmode_code"].to_cupy(),
        dtype=torch.int8,
    )
    high_priority_t = torch.as_tensor(
        df_part["high_priority"].to_cupy(),
        dtype=torch.bool,
    )

    codes_t, high_counts_t, low_counts_t = _query_core_count(
        shipmode_code_t,
        high_priority_t,
    )

    return cudf.DataFrame(
        {
            "shipmode_code": cudf.Series(codes_t),
            "high_line_count": cudf.Series(high_counts_t),
            "low_line_count": cudf.Series(low_counts_t),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    shipmode1: str = "MAIL",
    shipmode2: str = "SHIP",
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    high_priority1: str = "1-URGENT",
    high_priority2: str = "2-HIGH",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_shipmode,
            SUM(CASE
                WHEN o_orderpriority = '1-URGENT'
                  OR o_orderpriority = '2-HIGH'
                THEN 1 ELSE 0
            END) AS high_line_count,
            SUM(CASE
                WHEN o_orderpriority <> '1-URGENT'
                 AND o_orderpriority <> '2-HIGH'
                THEN 1 ELSE 0
            END) AS low_line_count
        FROM orders, lineitem
        WHERE
            o_orderkey = l_orderkey
            AND l_shipmode IN ('MAIL', 'SHIP')
            AND l_commitdate < l_receiptdate
            AND l_shipdate < l_commitdate
            AND l_receiptdate >= CAST('1994-01-01' AS date)
            AND l_receiptdate < CAST('1995-01-01' AS date)
        GROUP BY l_shipmode
        ORDER BY l_shipmode;

    Description:
        Full pipeline rewrite for TPC-H Q12. Dask-cuDF performs lazy column pruning,
        lineitem date/shipmode filtering, priority and shipmode encoding, and the
        orders-lineitem join. Unlike the reference plan, only compact columns
        (int8 shipmode_code and bool high_priority) are shuffled into the partition
        aggregation stage; date columns and strings are not carried through the join
        hot path. Each joined partition is then converted to torch tensors and
        reduced by one fused Triton kernel that scans the two compact columns once
        and produces the two fixed ship-mode count pairs. Dask-cuDF performs only
        the final tiny grouped sum, and the materialized cuDF result is ordered by
        l_shipmode.

    Params:
        shipmode1 (str): first ship mode literal, default 'MAIL'.
        shipmode2 (str): second ship mode literal, default 'SHIP'.
        start_date (str): inclusive receipt date lower bound.
        end_date (str): exclusive receipt date upper bound.
        high_priority1 (str): first high-priority order literal.
        high_priority2 (str): second high-priority order literal.
    """
    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)

    df_lineitem = tables["lineitem"]
    lineitem_mask = (
        df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])
        & (df_lineitem["l_commitdate"] < df_lineitem["l_receiptdate"])
        & (df_lineitem["l_shipdate"] < df_lineitem["l_commitdate"])
        & (df_lineitem["l_receiptdate"] >= start_ts)
        & (df_lineitem["l_receiptdate"] < end_ts)
    )

    df_lineitem_filtered = df_lineitem[lineitem_mask][["l_orderkey", "l_shipmode"]]
    df_lineitem_encoded = df_lineitem_filtered.assign(
        shipmode_code=(df_lineitem_filtered["l_shipmode"] == shipmode2).astype("int8")
    )[["l_orderkey", "shipmode_code"]]

    df_orders = tables["orders"][["o_orderkey", "o_orderpriority"]]
    high_priority_expr = (
        (df_orders["o_orderpriority"] == high_priority1)
        | (df_orders["o_orderpriority"] == high_priority2)
    )
    df_orders_encoded = df_orders.assign(high_priority=high_priority_expr)[
        ["o_orderkey", "high_priority"]
    ]

    joined = df_lineitem_encoded.merge(
        df_orders_encoded,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )[["shipmode_code", "high_priority"]]

    meta = cudf.DataFrame(
        {
            "shipmode_code": cudf.Series([], dtype="int8"),
            "high_line_count": cudf.Series([], dtype="int64"),
            "low_line_count": cudf.Series([], dtype="int64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_count,
        meta=meta,
    )

    reduced = (
        partials.groupby("shipmode_code")[["high_line_count", "low_line_count"]]
        .sum()
        .compute()
        .reset_index()
    )

    if reduced.shape[0] == 0:
        return cudf.DataFrame(
            {
                "l_shipmode": cudf.Series([], dtype="object"),
                "high_line_count": cudf.Series([], dtype="int64"),
                "low_line_count": cudf.Series([], dtype="int64"),
            }
        )

    codes = reduced["shipmode_code"].astype("int8").to_pandas().tolist()
    shipmodes = [shipmode2 if int(code) == 1 else shipmode1 for code in codes]
    reduced["l_shipmode"] = cudf.Series(shipmodes, dtype="object")

    out = reduced[
        ["l_shipmode", "high_line_count", "low_line_count"]
    ].sort_values("l_shipmode")

    return out.reset_index(drop=True)
