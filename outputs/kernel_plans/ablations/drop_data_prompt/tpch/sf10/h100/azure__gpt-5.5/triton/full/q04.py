import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _mark_late_lineitems_kernel(
    l_orderkey_ptr,
    l_commitdate_days_ptr,
    l_receiptdate_days_ptr,
    marker_ptr,
    n_lineitems,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_lineitems

    commit_days = tl.load(l_commitdate_days_ptr + offs, mask=mask, other=0)
    receipt_days = tl.load(l_receiptdate_days_ptr + offs, mask=mask, other=0)
    keep = mask & (commit_days < receipt_days)

    orderkeys = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    tl.store(marker_ptr + orderkeys, tl.full((BLOCK_SIZE,), 1, tl.uint8), mask=keep)


@triton.jit
def _count_q4_orders_kernel(
    o_orderkey_ptr,
    o_orderdate_days_ptr,
    o_orderpriority_codes_ptr,
    marker_ptr,
    counts_ptr,
    date_lo_days,
    date_hi_days,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
    NUM_PRIORITIES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    orderdate_days = tl.load(o_orderdate_days_ptr + offs, mask=mask, other=date_hi_days)
    date_keep = mask & (orderdate_days >= date_lo_days) & (orderdate_days < date_hi_days)

    orderkeys = tl.load(o_orderkey_ptr + offs, mask=date_keep, other=0)
    late_marker = tl.load(marker_ptr + orderkeys, mask=date_keep, other=0)
    exists_keep = date_keep & (late_marker != 0)

    prio = tl.load(o_orderpriority_codes_ptr + offs, mask=exists_keep, other=-1)

    ones = tl.full((BLOCK_SIZE,), 1, tl.int64)
    zeros = tl.full((BLOCK_SIZE,), 0, tl.int64)

    for p in tl.static_range(0, NUM_PRIORITIES):
        group_keep = exists_keep & (prio == p)
        block_count = tl.sum(tl.where(group_keep, ones, zeros), axis=0)
        tl.atomic_add(counts_ptr + p, block_count, sem="relaxed")
'''


def _load_kernels() -> ModuleType:
    """
    Write Triton kernels to a real temporary Python file and import them from disk.

    Triton JIT compilation runs from the imported on-disk module.  The host module
    keeps cuDF I/O and launch orchestration, while the bulk lineitem marking and
    order counting scans run in fused GPU kernels.
    """
    tmpdir = tempfile.mkdtemp(prefix="q4_triton_")
    path = os.path.join(tmpdir, "_q4_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q4_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton Q4 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result() -> cudf.DataFrame:
    """Build an empty cuDF result with the SQL result column names and dtypes."""
    return cudf.DataFrame(
        {
            "o_orderpriority": cudf.Series([], dtype="object"),
            "order_count": cudf.Series([], dtype="int64"),
        }
    )


def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_orderpriority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
    marker_size: int,
    mark_block_size: int = 1024,
    count_block_size: int = 1024,
) -> torch.Tensor:
    """
    Execute the Q4 hot path on the GPU with Triton.

    The first Triton kernel scans lineitem once and writes a compact GPU marker
    table keyed by l_orderkey for rows satisfying l_commitdate < l_receiptdate.
    The second Triton kernel scans orders once, applies the date predicate,
    probes the marker table for the EXISTS condition, and atomically accumulates
    the small fixed GROUP BY counts.  This avoids the reference plan's materialized
    boolean filters, torch.unique, and torch.isin passes, making the memory-bound
    query mostly two coalesced fused GPU scans plus a tiny output step.
    """
    device = o_orderkey.device
    counts = torch.zeros(num_priorities, dtype=torch.int64, device=device)
    marker = torch.zeros(max(1, marker_size), dtype=torch.uint8, device=device)

    n_lineitems = int(l_orderkey.numel())
    if n_lineitems > 0:
        mark_grid = (triton.cdiv(n_lineitems, mark_block_size),)
        _K._mark_late_lineitems_kernel[mark_grid](
            l_orderkey,
            l_commitdate_days,
            l_receiptdate_days,
            marker,
            n_lineitems,
            BLOCK_SIZE=mark_block_size,
            num_warps=4,
        )

    n_orders = int(o_orderkey.numel())
    if n_orders > 0 and num_priorities > 0:
        count_grid = (triton.cdiv(n_orders, count_block_size),)
        _K._count_q4_orders_kernel[count_grid](
            o_orderkey,
            o_orderdate_days,
            o_orderpriority_codes,
            marker,
            counts,
            date_lo_days,
            date_hi_days,
            n_orders,
            BLOCK_SIZE=count_block_size,
            NUM_PRIORITIES=num_priorities,
            num_warps=4,
        )

    return counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            o_orderpriority,
            count(*) AS order_count
        FROM
            orders
        WHERE
            o_orderdate >= CAST('1993-07-01' AS date)
            AND o_orderdate < CAST('1993-10-01' AS date)
            AND EXISTS (
                SELECT
                    *
                FROM
                    lineitem
                WHERE
                    l_orderkey = o_orderkey
                    AND l_commitdate < l_receiptdate)
        GROUP BY
            o_orderpriority
        ORDER BY
            o_orderpriority;

    Description:
        TPC-H Q4.  cuDF is used for table access, date-day tensor preparation,
        and the small string category mapping for o_orderpriority.  The bulk
        work runs on the GPU in Triton: one fused lineitem scan marks orderkeys
        having at least one late lineitem, and one fused orders scan applies the
        date filter, probes that marker table for the EXISTS predicate, and
        accumulates per-priority counts.  This replaces the reference plan's
        torch materialization, unique, isin, and bincount sequence with fewer
        memory-bound passes and fewer large temporaries.

    Params:
        tables (dict[str, cudf.DataFrame]): Input cuDF tables containing
            "orders" and "lineitem".
        date_lo (str): Inclusive lower bound for o_orderdate.
        date_hi (str): Exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    if len(df_orders) == 0:
        return _empty_result()

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    if num_priorities == 0:
        return _empty_result()

    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_days_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    l_receiptdate_days_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )

    max_orderkey = int(df_orders["o_orderkey"].max())
    if len(df_lineitem) > 0:
        max_orderkey = max(max_orderkey, int(df_lineitem["l_orderkey"].max()))
    marker_size = max_orderkey + 1

    counts_t = _query_core(
        o_orderkey_t,
        o_orderdate_days_t,
        o_priority_codes_t,
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
        marker_size,
    )

    nz_t = counts_t > 0
    priority_ids_t = torch.arange(num_priorities, device=counts_t.device, dtype=torch.int64)[nz_t]
    counts_nz_t = counts_t[nz_t]

    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[int(i)] for i in priority_ids_host]

    result = cudf.DataFrame(
        {
            "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
            "order_count": counts_nz_t,
        }
    )
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
