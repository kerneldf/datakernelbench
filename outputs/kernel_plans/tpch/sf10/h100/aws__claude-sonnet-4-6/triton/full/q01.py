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
# Triton kernel source – written to disk so @triton.jit works under exec/load
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Fused TPC-H Q1 kernel
#
# One pass over lineitem columns:
#   load shipdate (int32) → filter
#   conditional load qty, price, disc, tax (float64)
#   compute disc_price = price*(1-disc),  charge = disc_price*(1+tax)
#   accumulate 6 sums + 1 count per group via tl.atomic_add
#
# Groups are encoded as  rf_code * N_LS + ls_code  where N_LS <= 16.
# With <=6 groups total the output buffer is tiny; all accumulators stay hot.
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w  in [4, 8]
        for s  in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=[
        "out_sum_qty_ptr",
        "out_sum_price_ptr",
        "out_sum_disc_price_ptr",
        "out_sum_charge_ptr",
        "out_sum_disc_ptr",
        "out_count_ptr",
    ],
)
@triton.jit
def _q1_kernel(
    shipdate_ptr,          # int32
    rf_ptr,                # int32  returnflag code
    ls_ptr,                # int32  linestatus code
    qty_ptr,               # float64
    price_ptr,             # float64
    disc_ptr,              # float64
    tax_ptr,               # float64
    shipdate_hi: tl.constexpr,  # int32  epoch-days bound
    n_ls: tl.constexpr,    # number of distinct linestatus codes (stride)
    n_groups: tl.constexpr,# total groups = n_rf * n_ls
    out_sum_qty_ptr,       # float64 [n_groups]
    out_sum_price_ptr,
    out_sum_disc_price_ptr,
    out_sum_charge_ptr,
    out_sum_disc_ptr,
    out_count_ptr,         # int64   [n_groups]
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load shipdate first (cheap int32); OOB lanes get shipdate_hi+1 → filtered
    sd = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_hi + 1)
    keep = mask & (sd <= shipdate_hi)

    # Conditional loads – only kept lanes need these bytes
    rf    = tl.load(rf_ptr   + offs, mask=keep, other=0)
    ls    = tl.load(ls_ptr   + offs, mask=keep, other=0)
    qty   = tl.load(qty_ptr  + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc  = tl.load(disc_ptr  + offs, mask=keep, other=0.0)
    tax   = tl.load(tax_ptr   + offs, mask=keep, other=0.0)

    disc_price = price * (1.0 - disc)
    charge     = disc_price * (1.0 + tax)

    # group index
    grp = rf * n_ls + ls   # int32

    # Scatter-add per group.  n_groups <= 16 so static loop is cheap.
    for g in tl.static_range(n_groups):
        g_mask = keep & (grp == g)
        tl.atomic_add(out_sum_qty_ptr        + g, tl.sum(tl.where(g_mask, qty,        0.0)))
        tl.atomic_add(out_sum_price_ptr      + g, tl.sum(tl.where(g_mask, price,      0.0)))
        tl.atomic_add(out_sum_disc_price_ptr + g, tl.sum(tl.where(g_mask, disc_price, 0.0)))
        tl.atomic_add(out_sum_charge_ptr     + g, tl.sum(tl.where(g_mask, charge,     0.0)))
        tl.atomic_add(out_sum_disc_ptr       + g, tl.sum(tl.where(g_mask, disc,       0.0)))
        cnt = tl.sum(tl.where(g_mask, 1, 0).to(tl.int64))
        tl.atomic_add(out_count_ptr          + g, cnt)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q1_triton_")
    path   = os.path.join(tmpdir, "_q1_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q1_kernels", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()   # compile once at import time


# ---------------------------------------------------------------------------
# Host-side launcher
# ---------------------------------------------------------------------------

def _launch_q1(
    l_shipdate_days:  torch.Tensor,   # int32
    l_rf_code:        torch.Tensor,   # int32
    l_ls_code:        torch.Tensor,   # int32
    l_quantity:       torch.Tensor,   # float64
    l_extendedprice:  torch.Tensor,   # float64
    l_discount:       torch.Tensor,   # float64
    l_tax:            torch.Tensor,   # float64
    shipdate_hi_days: int,
    n_rf:             int,
    n_ls:             int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """
    Launches the fused Triton kernel.
    Returns (sum_qty, sum_price, sum_disc_price, sum_charge, sum_disc, count)
    each of length n_rf * n_ls (some groups may be zero if absent).
    """
    dev      = l_quantity.device
    n        = l_quantity.numel()
    n_groups = n_rf * n_ls

    out_sum_qty        = torch.zeros(n_groups, dtype=torch.float64, device=dev)
    out_sum_price      = torch.zeros(n_groups, dtype=torch.float64, device=dev)
    out_sum_disc_price = torch.zeros(n_groups, dtype=torch.float64, device=dev)
    out_sum_charge     = torch.zeros(n_groups, dtype=torch.float64, device=dev)
    out_sum_disc       = torch.zeros(n_groups, dtype=torch.float64, device=dev)
    out_count          = torch.zeros(n_groups, dtype=torch.int64,   device=dev)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    _K._q1_kernel[grid](
        l_shipdate_days,
        l_rf_code,
        l_ls_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        shipdate_hi_days,   # constexpr – passed as Python int → Triton accepts
        n_ls,
        n_groups,
        out_sum_qty,
        out_sum_price,
        out_sum_disc_price,
        out_sum_charge,
        out_sum_disc,
        out_count,
        n,
    )

    return (
        out_sum_qty,
        out_sum_price,
        out_sum_disc_price,
        out_sum_charge,
        out_sum_disc,
        out_count,
    )


# ---------------------------------------------------------------------------
# run_query
# ---------------------------------------------------------------------------

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_hi: str = "1998-09-02",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_returnflag, l_linestatus,
               sum(l_quantity)                               AS sum_qty,
               sum(l_extendedprice)                          AS sum_base_price,
               sum(l_extendedprice * (1 - l_discount))       AS sum_disc_price,
               sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
               avg(l_quantity)                               AS avg_qty,
               avg(l_extendedprice)                          AS avg_price,
               avg(l_discount)                               AS avg_disc,
               count(*)                                      AS count_order
        FROM lineitem
        WHERE l_shipdate <= CAST('1998-09-02' AS date)
        GROUP BY l_returnflag, l_linestatus
        ORDER BY l_returnflag, l_linestatus;

    Description:
        TPC-H Q1 pricing summary.

        Hot path (memory-bound column scan, ~60 M rows):
          • A single fused Triton kernel does filter → project → atomic-add
            in ONE pass over all columns, avoiding N separate cuDF/torch eager
            passes that would each re-read the full table from HBM.
          • Shipdate int32 is loaded first; only passing rows load the heavier
            float64 columns, saving bandwidth when selectivity < 100 %.
          • n_groups ≤ 16 → static loop unrolled at JIT time; no hash-table.

        cuDF is used only for cheap categorical encoding and final string
        reconstruction.

    Params:
        tables      : dict with key "lineitem" → cudf.DataFrame.
        shipdate_hi : upper-bound ship date filter (inclusive), YYYY-MM-DD.
    """
    df_lineitem = tables["lineitem"]

    # ── date bound (int32 epoch days) ───────────────────────────────────────
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # ── categorical codes for returnflag / linestatus ────────────────────────
    rf_cat  = df_lineitem["l_returnflag"].astype("category")
    ls_cat  = df_lineitem["l_linestatus"].astype("category")
    rf_cats = rf_cat.cat.categories.to_pandas().tolist()   # e.g. ['A','N','R']
    ls_cats = ls_cat.cat.categories.to_pandas().tolist()   # e.g. ['F','O']
    n_rf    = len(rf_cats)
    n_ls    = len(ls_cats)

    rf_code_t = torch.as_tensor(rf_cat.cat.codes.astype("int32").to_cupy())
    ls_code_t = torch.as_tensor(ls_cat.cat.codes.astype("int32").to_cupy())

    # ── numeric tensors ──────────────────────────────────────────────────────
    qty_t   = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(),       dtype=torch.float64)
    price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(),  dtype=torch.float64)
    disc_t  = torch.as_tensor(df_lineitem["l_discount"].to_cupy(),       dtype=torch.float64)
    tax_t   = torch.as_tensor(df_lineitem["l_tax"].to_cupy(),            dtype=torch.float64)
    sd_t    = torch.as_tensor(
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    )

    # ── fused Triton kernel ──────────────────────────────────────────────────
    (
        sum_qty, sum_price, sum_disc_price,
        sum_charge, sum_disc, count,
    ) = _launch_q1(
        sd_t, rf_code_t, ls_code_t,
        qty_t, price_t, disc_t, tax_t,
        shipdate_hi_days, n_rf, n_ls,
    )

    # ── reconstruct per-group result (only non-zero groups) ──────────────────
    # Build all (rf, ls) pairs in code order, filter those with count > 0.
    n_groups = n_rf * n_ls
    all_rf   = torch.arange(n_rf, device=qty_t.device).repeat_interleave(n_ls)  # 0..n_rf-1, each n_ls times
    all_ls   = torch.arange(n_ls, device=qty_t.device).repeat(n_rf)             # 0..n_ls-1, repeated n_rf times

    present  = count > 0
    rf_idx   = all_rf[present].cpu().tolist()
    ls_idx   = all_ls[present].cpu().tolist()

    sum_qty_out        = sum_qty[present]
    sum_price_out      = sum_price[present]
    sum_disc_price_out = sum_disc_price[present]
    sum_charge_out     = sum_charge[present]
    sum_disc_out       = sum_disc[present]
    count_out          = count[present]
    count_f            = count_out.to(torch.float64)

    avg_qty_out   = sum_qty_out   / count_f
    avg_price_out = sum_price_out / count_f
    avg_disc_out  = sum_disc_out  / count_f

    # The groups are already in (rf_code, ls_code) order because we iterate
    # rf outer, ls inner → matches lexicographic order over the sorted
    # category lists, which is the ORDER BY result.
    rf_strs = [rf_cats[i] for i in rf_idx]
    ls_strs = [ls_cats[i] for i in ls_idx]

    return cudf.DataFrame({
        "l_returnflag":  cudf.Series(rf_strs),
        "l_linestatus":  cudf.Series(ls_strs),
        "sum_qty":        sum_qty_out,
        "sum_base_price": sum_price_out,
        "sum_disc_price": sum_disc_price_out,
        "sum_charge":     sum_charge_out,
        "avg_qty":        avg_qty_out,
        "avg_price":      avg_price_out,
        "avg_disc":       avg_disc_out,
        "count_order":    count_out,
    })
