from __future__ import annotations

import importlib.util
import linecache
import os
import tempfile
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _fill_i8_kernel(ptr, n_elements, value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    tl.store(ptr + offs, value, mask=mask)


@triton.jit
def _fill_i64_kernel(ptr, n_elements, value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    tl.store(ptr + offs, value, mask=mask)


@triton.jit
def _build_priority_lookup_kernel(
    o_orderkey_ptr,
    priority_high_ptr,
    priority_lookup_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    keys = tl.load(o_orderkey_ptr + offs, mask=mask, other=0)
    vals = tl.load(priority_high_ptr + offs, mask=mask, other=0)
    tl.store(priority_lookup_ptr + keys, vals, mask=mask)


@triton.jit
def _q12_scan_kernel(
    l_orderkey_ptr,
    l_shipmode_is_mode2_ptr,
    l_commitdate_ptr,
    l_receiptdate_ptr,
    l_shipdate_ptr,
    priority_lookup_ptr,
    out_ptr,
    n_elements,
    receipt_lo_days,
    receipt_hi_days,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    lane_mask = offs < n_elements

    commit_d = tl.load(l_commitdate_ptr + offs, mask=lane_mask, other=0)
    receipt_d = tl.load(l_receiptdate_ptr + offs, mask=lane_mask, other=receipt_hi_days)
    ship_d = tl.load(l_shipdate_ptr + offs, mask=lane_mask, other=0)

    date_keep = (
        lane_mask
        & (commit_d < receipt_d)
        & (ship_d < commit_d)
        & (receipt_d >= receipt_lo_days)
        & (receipt_d < receipt_hi_days)
    )

    order_keys = tl.load(l_orderkey_ptr + offs, mask=date_keep, other=0)
    prio = tl.load(priority_lookup_ptr + order_keys, mask=date_keep, other=-1)
    is_mode2 = tl.load(l_shipmode_is_mode2_ptr + offs, mask=date_keep, other=0) != 0

    keep = date_keep & (prio >= 0)
    high = prio == 1
    low = prio == 0
    mode0 = is_mode2 == 0
    mode1 = is_mode2

    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    zero = tl.full((BLOCK_SIZE,), 0, tl.int64)

    high0 = tl.sum(tl.where(keep & mode0 & high, one, zero))
    high1 = tl.sum(tl.where(keep & mode1 & high, one, zero))
    low0 = tl.sum(tl.where(keep & mode0 & low, one, zero))
    low1 = tl.sum(tl.where(keep & mode1 & low, one, zero))

    tl.atomic_add(out_ptr + 0, high0)
    tl.atomic_add(out_ptr + 1, high1)
    tl.atomic_add(out_ptr + 2, low0)
    tl.atomic_add(out_ptr + 3, low1)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q12_triton_")
    path = os.path.join(tmpdir, "_q12_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q12_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _triton_fill_i8(tensor: torch.Tensor, value: int, block_size: int = 1024) -> None:
    """Run a Triton GPU fill for int8 buffers used by the order-priority lookup table."""
    n = tensor.numel()
    if n == 0:
        return
    grid = (triton.cdiv(n, block_size),)
    _K._fill_i8_kernel[grid](tensor, n, value, BLOCK_SIZE=block_size, num_warps=4)


def _triton_fill_i64(tensor: torch.Tensor, value: int, block_size: int = 1024) -> None:
    """Run a Triton GPU fill for int64 aggregate output buffers."""
    n = tensor.numel()
    if n == 0:
        return
    grid = (triton.cdiv(n, block_size),)
    _K._fill_i64_kernel[grid](tensor, n, value, BLOCK_SIZE=block_size, num_warps=4)


def _query_core(
    l_orderkey: torch.Tensor,
    l_shipmode_is_mode2: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderkey: torch.Tensor,
    o_orderpriority_high: torch.Tensor,
    lookup_size: int,
    receipt_lo_days: int,
    receipt_hi_days: int,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU path: Triton initializes a dense order-key priority lookup, scatters order priority flags,
    then performs one fused scan over shipmode-filtered lineitem rows. The scan combines date
    predicates, priority lookup, projection, and the two-group count aggregate in one pass, avoiding
    the large cuDF join and PyTorch eager temporary masks from the reference.
    """
    device = l_orderkey.device
    out = torch.empty((4,), dtype=torch.int64, device=device)

    if l_orderkey.numel() == 0 or lookup_size <= 0:
        _triton_fill_i64(out, 0)
        return out[:2], out[2:]

    priority_lookup = torch.empty((lookup_size,), dtype=torch.int8, device=device)

    _triton_fill_i8(priority_lookup, -1, block_size=block_size)
    _triton_fill_i64(out, 0, block_size=block_size)

    n_orders = o_orderkey.numel()
    if n_orders > 0:
        build_grid = (triton.cdiv(n_orders, block_size),)
        _K._build_priority_lookup_kernel[build_grid](
            o_orderkey,
            o_orderpriority_high,
            priority_lookup,
            n_orders,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )

    n_line = l_orderkey.numel()
    scan_grid = (triton.cdiv(n_line, block_size),)
    _K._q12_scan_kernel[scan_grid](
        l_orderkey,
        l_shipmode_is_mode2,
        l_commitdate_days,
        l_receiptdate_days,
        l_shipdate_days,
        priority_lookup,
        out,
        n_line,
        receipt_lo_days,
        receipt_hi_days,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )

    return out[:2], out[2:]


def _make_result(names: list[str], high_counts: list[int], low_counts: list[int]) -> cudf.DataFrame:
    """Build the final cuDF result on the host side with the SQL-required ordering by ship mode."""
    ordered = sorted(range(2), key=lambda i: names[i])
    return cudf.DataFrame(
        {
            "l_shipmode": [names[i] for i in ordered],
            "high_line_count": [high_counts[i] for i in ordered],
            "low_line_count": [low_counts[i] for i in ordered],
        }
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipmode1: str = "MAIL",
    shipmode2: str = "SHIP",
    receipt_lo: str = "1994-01-01",
    receipt_hi: str = "1995-01-01",
    priority1: str = "1-URGENT",
    priority2: str = "2-HIGH",
) -> cudf.DataFrame:
    """
    SQL:
      SELECT l_shipmode,
             SUM(CASE WHEN o_orderpriority = '1-URGENT'
                       OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count,
             SUM(CASE WHEN o_orderpriority <> '1-URGENT'
                       AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count
      FROM orders, lineitem
      WHERE o_orderkey = l_orderkey
        AND l_shipmode IN ('MAIL', 'SHIP')
        AND l_commitdate < l_receiptdate
        AND l_shipdate < l_commitdate
        AND l_receiptdate >= CAST('1994-01-01' AS date)
        AND l_receiptdate < CAST('1995-01-01' AS date)
      GROUP BY l_shipmode
      ORDER BY l_shipmode;

    Description:
      TPC-H Q12. cuDF performs string work only: it filters lineitem to the requested ship modes
      and encodes high-priority orders from string columns. The hot relational work runs on the GPU
      in Triton: a compact order-key priority lookup replaces the large orders-lineitem cuDF join,
      and a fused Triton scan applies date predicates and accumulates the two shipmode aggregates.
      This should be faster for the memory-bound query because it avoids materializing joined rows,
      avoids PyTorch eager masks/scatter temporaries, conditionally loads order priority only after
      date predicates pass, and performs the final count aggregation in one GPU pass.

    Params:
      tables: dictionary containing cuDF DataFrames "orders" and "lineitem".
      shipmode1, shipmode2: allowed shipping modes; output is ordered alphabetically by mode name.
      receipt_lo, receipt_hi: inclusive/exclusive receipt-date bounds, converted to int32 epoch days.
      priority1, priority2: order-priority values counted as high priority.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    names = [shipmode1, shipmode2]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    mode_mask = (df_lineitem["l_shipmode"] == shipmode1) | (df_lineitem["l_shipmode"] == shipmode2)
    li = df_lineitem[
        ["l_orderkey", "l_shipmode", "l_commitdate", "l_receiptdate", "l_shipdate"]
    ][mode_mask]

    n_li = len(li)
    if n_li == 0:
        return _make_result(names, [0, 0], [0, 0])

    l_orderkey_t = torch.as_tensor(li["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_shipmode_is_mode2_t = torch.as_tensor(
        ((li["l_shipmode"] == shipmode2).astype("int8")).to_cupy(),
        dtype=torch.int8,
    )
    l_commit_t = torch.as_tensor(
        ((li["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    l_receipt_t = torch.as_tensor(
        ((li["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    l_ship_t = torch.as_tensor(
        ((li["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )

    n_orders = len(df_orders)
    li_max_key = int(li["l_orderkey"].max()) if n_li > 0 else -1
    order_max_key = int(df_orders["o_orderkey"].max()) if n_orders > 0 else -1
    lookup_size = max(li_max_key, order_max_key) + 1

    if n_orders > 0:
        o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
        priority_high_s = (
            (df_orders["o_orderpriority"] == priority1)
            | (df_orders["o_orderpriority"] == priority2)
        ).astype("int8")
        priority_high_t = torch.as_tensor(priority_high_s.to_cupy(), dtype=torch.int8)
    else:
        o_orderkey_t = torch.empty((0,), dtype=torch.int64, device=l_orderkey_t.device)
        priority_high_t = torch.empty((0,), dtype=torch.int8, device=l_orderkey_t.device)

    high_counts_t, low_counts_t = _query_core(
        l_orderkey_t,
        l_shipmode_is_mode2_t,
        l_commit_t,
        l_receipt_t,
        l_ship_t,
        o_orderkey_t,
        priority_high_t,
        lookup_size,
        receipt_lo_days,
        receipt_hi_days,
    )

    high_counts = [int(x) for x in high_counts_t.cpu().tolist()]
    low_counts = [int(x) for x in low_counts_t.cpu().tolist()]
    return _make_result(names, high_counts, low_counts)
