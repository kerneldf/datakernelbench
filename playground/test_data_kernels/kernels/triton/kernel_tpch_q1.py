"""TPC-H Q1 -- Pricing Summary Report, fused Triton kernel.

SQL:
    SELECT l_returnflag, l_linestatus,
           SUM(l_quantity)                                 AS sum_qty,
           SUM(l_extendedprice)                            AS sum_base_price,
           SUM(l_extendedprice * (1 - l_discount))         AS sum_disc_price,
           SUM(l_extendedprice*(1-l_discount)*(1+l_tax))   AS sum_charge,
           AVG(l_quantity), AVG(l_extendedprice), AVG(l_discount),
           COUNT(*)
    FROM   lineitem
    WHERE  l_shipdate <= DATE '1998-12-01' - INTERVAL '90' DAY
    GROUP BY l_returnflag, l_linestatus
    ORDER BY l_returnflag, l_linestatus;

Fuses Filter -> Assign -> GroupBy -> Aggregate into a single GPU pass.
cuDF needs ~10+ kernel launches; Triton does one pass (plus a lightweight
group-encoding step) with per-group atomic accumulation.
"""

import re as _re
from itertools import product

import cudf
import torch
import triton
import triton.language as tl
import pandas as pd

from fastframe import register_kernel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_NS_PER_UNIT = {
    "datetime64[ns]": 1,
    "datetime64[us]": 1_000,
    "datetime64[ms]": 1_000_000,
    "datetime64[s]":  1_000_000_000,
}
_RF_KEYS = ["A", "N", "R"]
_LS_KEYS = ["F", "O"]
_NUM_GROUPS = len(_RF_KEYS) * len(_LS_KEYS)  # 6


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _date_to_raw(date_str, dtype_str):
    """Convert date string to raw int matching a column's datetime resolution."""
    return pd.Timestamp(date_str).value // _NS_PER_UNIT.get(dtype_str, 1)


def _encode_groups(df):
    """Encode (l_returnflag, l_linestatus) -> int32 group id (0..5).

    Mapping: A=0 N=1 R=2  x  F=0 O=1  ->  gid = rf_idx*2 + ls_idx
    """
    rf, ls = df["l_returnflag"], df["l_linestatus"]
    rf_id = (torch.as_tensor((rf == "N").astype("int32"))
             + torch.as_tensor((rf == "R").astype("int32")) * 2)
    ls_id = torch.as_tensor((ls == "O").astype("int32"))
    return rf_id * 2 + ls_id


def _build_result(s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count):
    """Convert per-group accumulators into a cuDF DataFrame."""
    vals = torch.stack([s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count]).cpu().numpy()
    rows = []
    for g, (rf, ls) in enumerate(product(_RF_KEYS, _LS_KEYS)):
        cnt = float(vals[5, g])
        if cnt > 0:
            rows.append({
                "l_returnflag": rf, "l_linestatus": ls,
                "sum_qty": float(vals[0, g]), "sum_base_price": float(vals[1, g]),
                "sum_disc_price": float(vals[2, g]), "sum_charge": float(vals[3, g]),
                "avg_qty": float(vals[0, g]) / cnt, "avg_price": float(vals[1, g]) / cnt,
                "avg_disc": float(vals[4, g]) / cnt, "count_order": int(cnt),
            })
    return cudf.DataFrame(rows)


def _q1_prepare(df, cutoff_date):
    """Extract tensors, group ids, and date cutoff from a lineitem DataFrame."""
    dtype_str = str(df["l_shipdate"].dtype)
    cutoff_raw = _date_to_raw(cutoff_date, dtype_str)
    qty   = torch.as_tensor(df["l_quantity"]).double()
    price = torch.as_tensor(df["l_extendedprice"]).double()
    disc  = torch.as_tensor(df["l_discount"]).double()
    tax   = torch.as_tensor(df["l_tax"]).double()
    shipdate = torch.as_tensor(df["l_shipdate"].astype("int64"))
    gid = _encode_groups(df)
    return qty, price, disc, tax, shipdate, gid, cutoff_raw


# ---------------------------------------------------------------------------
# Triton kernel + launcher
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    # Every atomic accumulator must be zeroed between autotune trials.
    reset_to_zero=["s_qty_ptr", "s_bprice_ptr", "s_dprice_ptr",
                   "s_charge_ptr", "s_disc_ptr", "s_count_ptr"],
)
@triton.jit
def _tpch_q1_kernel(
    qty_ptr, price_ptr, disc_ptr, tax_ptr,
    shipdate_ptr, gid_ptr,
    cutoff_raw,
    s_qty_ptr, s_bprice_ptr, s_dprice_ptr,
    s_charge_ptr, s_disc_ptr, s_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=cutoff_raw + 1)
    keep = mask & (shipdate <= cutoff_raw)

    qty   = tl.load(qty_ptr   + offs, mask=keep, other=0.0).to(tl.float64)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0).to(tl.float64)
    disc  = tl.load(disc_ptr  + offs, mask=keep, other=0.0).to(tl.float64)
    tax   = tl.load(tax_ptr   + offs, mask=keep, other=0.0).to(tl.float64)
    gid   = tl.load(gid_ptr   + offs, mask=keep, other=0)

    disc_price = price * (1.0 - disc)
    charge     = disc_price * (1.0 + tax)

    for g in tl.static_range(6):
        g_mask = keep & (gid == g)
        tl.atomic_add(s_qty_ptr    + g, tl.sum(tl.where(g_mask, qty,        0.0)))
        tl.atomic_add(s_bprice_ptr + g, tl.sum(tl.where(g_mask, price,      0.0)))
        tl.atomic_add(s_dprice_ptr + g, tl.sum(tl.where(g_mask, disc_price, 0.0)))
        tl.atomic_add(s_charge_ptr + g, tl.sum(tl.where(g_mask, charge,     0.0)))
        tl.atomic_add(s_disc_ptr   + g, tl.sum(tl.where(g_mask, disc,       0.0)))
        tl.atomic_add(s_count_ptr  + g, tl.sum(tl.where(g_mask, 1.0,        0.0)))


def tpch_q1(df, cutoff_date="1998-09-02"):
    """Run TPC-H Q1 via the fused Triton kernel. Returns cuDF DataFrame."""
    qty, price, disc, tax, shipdate, gid, cutoff_raw = _q1_prepare(
        df, cutoff_date,
    )
    n = len(df)
    dev = qty.device
    s_qty    = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_bprice = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_dprice = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_charge = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_disc   = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_count  = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _tpch_q1_kernel[grid](
        qty, price, disc, tax, shipdate, gid, cutoff_raw,
        s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count, n,
    )
    return _build_result(s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count).sort_values(
        ["l_returnflag", "l_linestatus"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# FastFrame integration
# ---------------------------------------------------------------------------
# Plan signature:
#   filter(l_shipdate) -> assign
#   -> groupby(l_returnflag,l_linestatus) -> agg(count,mean,sum) -> sort

_FILTER_RE = _re.compile(
    r"^\s*(\w+)\s*(<=|>=|<|>|==|!=)\s*(?:['\"]([^'\"]+)['\"]|@(\w+))\s*$"
)


def _parse_q1_filter(query_str, local_dict=None):
    """Parse Q1 filter string -> (column, cutoff_date_str)."""
    local_dict = local_dict or {}
    m = _FILTER_RE.match(query_str)
    if m is None:
        raise ValueError(f"Cannot parse Q1 filter: {query_str!r}")
    return m.group(1), m.group(3) or str(local_dict[m.group(4)])


@register_kernel("filter(l_shipdate) -> assign -> groupby(l_returnflag,l_linestatus) -> agg(count,mean,sum) -> sort")
def tpch_q1_fastframe(df, plan):
    filter_step = plan._steps[0]
    local_dict = filter_step.kwargs.get("local_dict", {})
    _, cutoff_str = _parse_q1_filter(filter_step.query_str, local_dict)
    return tpch_q1(df, cutoff_date=cutoff_str)
