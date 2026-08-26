import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source — written to disk so @triton.jit can be used safely
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q12_kernel(
    commitdate_ptr,   # int32 epoch days
    receiptdate_ptr,  # int32 epoch days
    shipdate_ptr,     # int32 epoch days
    shipmode_ptr,     # int32: 0=shipmode1, 1=shipmode2
    priority_ptr,     # int32: 1=high, 0=low
    receipt_lo: tl.constexpr,  # int32
    receipt_hi: tl.constexpr,  # int32
    out_ptr,          # int64[4]: [high0, low0, high1, low1]
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load receipt date first — cheap predicate to gate other loads
    receiptdate = tl.load(receiptdate_ptr + offs, mask=mask, other=receipt_lo)  # fails receipt>=lo if OOB

    # Receipt date range filter
    keep = mask & (receiptdate >= receipt_lo) & (receiptdate < receipt_hi)

    # Conditionally load commit and ship dates (low selectivity optimization)
    commitdate = tl.load(commitdate_ptr + offs, mask=keep, other=receiptdate)
    shipdate   = tl.load(shipdate_ptr   + offs, mask=keep, other=commitdate)

    # Full predicate: commit < receipt AND ship < commit
    keep = keep & (commitdate < receiptdate) & (shipdate < commitdate)

    # Load shipmode (0 or 1) and priority (0 or 1)
    shipmode = tl.load(shipmode_ptr  + offs, mask=keep, other=0)
    priority = tl.load(priority_ptr  + offs, mask=keep, other=0)

    # Compute per-group counts in registers
    # Group 0 (shipmode==0): high and low
    g0 = keep & (shipmode == 0)
    high0 = tl.sum(tl.where(g0 & (priority == 1), 1, 0).to(tl.int64))
    low0  = tl.sum(tl.where(g0 & (priority == 0), 1, 0).to(tl.int64))

    # Group 1 (shipmode==1): high and low
    g1 = keep & (shipmode == 1)
    high1 = tl.sum(tl.where(g1 & (priority == 1), 1, 0).to(tl.int64))
    low1  = tl.sum(tl.where(g1 & (priority == 0), 1, 0).to(tl.int64))

    # Atomic accumulate into output buffer [high0, low0, high1, low1]
    tl.atomic_add(out_ptr + 0, high0)
    tl.atomic_add(out_ptr + 1, low0)
    tl.atomic_add(out_ptr + 2, high1)
    tl.atomic_add(out_ptr + 3, low1)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q12_triton_")
    path = os.path.join(tmpdir, "_q12_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q12_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q12(
    commitdate_t: torch.Tensor,
    receiptdate_t: torch.Tensor,
    shipdate_t: torch.Tensor,
    shipmode_t: torch.Tensor,
    priority_t: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> torch.Tensor:
    """
    Launch the fused Triton kernel that performs:
      filter (date predicates) → project (group/priority) → aggregate (4 counts)
    Returns int64 tensor [high0, low0, high1, low1] on GPU.
    Memory-bound: one pass over 5 columns, no intermediate materialisation.
    """
    n = commitdate_t.numel()
    out = torch.zeros(4, dtype=torch.int64, device=commitdate_t.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q12_kernel[grid](
        commitdate_t,
        receiptdate_t,
        shipdate_t,
        shipmode_t,
        priority_t,
        receipt_lo_days,
        receipt_hi_days,
        out,
        n,
    )
    return out


def _query_core(
    l_shipmode_code: torch.Tensor,
    o_orderpriority_high: torch.Tensor,
    l_commitdate: torch.Tensor,
    l_receiptdate: torch.Tensor,
    l_shipdate: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused Triton scan: filter + group-by (2 shipmodes) + aggregate counts.
    Replaces the eager PyTorch mask + scatter_add approach with a single kernel
    launch — fewer HBM passes, no intermediate masked tensors.
    """
    out = _launch_q12(
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        l_shipmode_code,
        o_orderpriority_high,
        receipt_lo_days,
        receipt_hi_days,
    )
    # out = [high0, low0, high1, low1]
    group_ids = torch.arange(2, device=out.device, dtype=torch.int64)
    high_counts = torch.stack([out[0], out[2]])
    low_counts  = torch.stack([out[1], out[3]])
    return group_ids, high_counts, low_counts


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
               SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
               SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
        FROM orders, lineitem
        WHERE o_orderkey = l_orderkey
          AND l_shipmode IN ('MAIL','SHIP')
          AND l_commitdate < l_receiptdate
          AND l_shipdate < l_commitdate
          AND l_receiptdate >= '1994-01-01'
          AND l_receiptdate < '1995-01-01'
        GROUP BY l_shipmode
        ORDER BY l_shipmode;

    Description:
        TPC-H Q12 — counts urgent/high vs other priority orders by ship mode.

        Pipeline:
          1. cuDF: pre-filter lineitem to two ship modes; merge with orders
             (reduces data before GPU scan — string work stays in cuDF).
          2. cuDF → int32 epoch-days tensors for three date columns; int32
             tensors for shipmode code (0/1) and priority flag (0/1).
          3. Triton fused kernel: one pass over the 5 columns — applies all
             date predicates in registers, accumulates 4 int64 counters
             (high/low × 2 modes) via tl.atomic_add. No intermediate masked
             tensors, no scatter_add, minimal HBM traffic.

        Why faster than reference:
          * Single kernel launch vs. multiple eager ops (mask, index, scatter).
          * Conditional loads on commit/ship date only for rows that pass the
            cheaper receipt-date range check (low selectivity guard).
          * autotune picks optimal BLOCK_SIZE for H100 HBM3 bandwidth (3.35 TB/s).

    Params:
        tables:      dict with 'orders' and 'lineitem' cudf.DataFrames.
        shipmode1:   first shipping mode string (default 'MAIL').
        shipmode2:   second shipping mode string (default 'SHIP').
        receipt_lo:  lower bound for l_receiptdate (inclusive), ISO date string.
        receipt_hi:  upper bound for l_receiptdate (exclusive), ISO date string.
        priority1:   first high-priority label (default '1-URGENT').
        priority2:   second high-priority label (default '2-HIGH').
    """
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # --- cuDF: string/join work ---
    # Pre-filter lineitem to the two ship modes before the join
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])]

    # Select only the columns we need to minimise join cost
    li = li[["l_orderkey", "l_shipmode", "l_commitdate", "l_receiptdate", "l_shipdate"]]
    ord_small = df_orders[["o_orderkey", "o_orderpriority"]]

    joined = li.merge(ord_small, left_on="l_orderkey", right_on="o_orderkey", how="inner")

    # Encode shipmode: shipmode1 → 0, shipmode2 → 1
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")

    # Encode priority: high → 1, low → 0
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    # --- Convert to GPU tensors (int32 epoch days) ---
    def _date_to_days(series: cudf.Series) -> torch.Tensor:
        return torch.as_tensor(
            (series.astype("int64") // 86400).astype("int32").to_cupy()
        )

    l_commit_t  = _date_to_days(joined["l_commitdate"])
    l_receipt_t = _date_to_days(joined["l_receiptdate"])
    l_ship_t    = _date_to_days(joined["l_shipdate"])
    shipmode_t  = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int32)
    priority_t  = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int32)

    # --- Fused Triton kernel ---
    group_ids, high_counts, low_counts = _query_core(
        shipmode_t,
        priority_t,
        l_commit_t,
        l_receipt_t,
        l_ship_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    # --- Decode results ---
    # group 0 → shipmode1, group 1 → shipmode2; sort alphabetically
    names   = [shipmode1, shipmode2]   # index 0 → MAIL, 1 → SHIP (by construction)
    ordered = sorted(range(2), key=lambda i: names[i])
    hc_host = high_counts.cpu().tolist()
    lc_host = low_counts.cpu().tolist()

    result = cudf.DataFrame({
        "l_shipmode":      [names[i] for i in ordered],
        "high_line_count": [hc_host[i] for i in ordered],
        "low_line_count":  [lc_host[i] for i in ordered],
    })
    return result
