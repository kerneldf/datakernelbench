"""TPC-H Q6 -- Revenue from discounted shipments, fused Triton kernel.

SQL:
    SELECT SUM(l_extendedprice * l_discount) AS revenue
    FROM lineitem
    WHERE l_shipdate >= DATE '1994-01-01'
      AND l_shipdate < DATE '1995-01-01'
      AND l_discount BETWEEN 0.05 AND 0.07
      AND l_quantity < 24;

Fuses Filter -> Project -> Aggregate into a single GPU pass.
cuDF needs ~8 kernel launches (4 comparisons, combine masks, filter copy,
multiply, sum).  Triton evaluates all predicates in registers, conditionally
loads price only for the ~1-2% of qualifying rows, and reduces with one
atomic per block.
"""

import re as _re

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

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _date_to_raw(date_str, dtype_str):
    """Convert date string to raw int matching a column's datetime resolution."""
    return pd.Timestamp(date_str).value // _NS_PER_UNIT.get(dtype_str, 1)


def _q6_prepare(df, start_date, end_date):
    """Extract tensors and date bounds from a lineitem DataFrame."""
    dtype_str = str(df["l_shipdate"].dtype)
    price    = torch.as_tensor(df["l_extendedprice"]).double()
    discount = torch.as_tensor(df["l_discount"]).double()
    quantity = torch.as_tensor(df["l_quantity"]).double()
    shipdate = torch.as_tensor(df["l_shipdate"].astype("int64"))
    date_lo  = _date_to_raw(start_date, dtype_str)
    date_hi  = _date_to_raw(end_date, dtype_str)
    return price, discount, quantity, shipdate, date_lo, date_hi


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
    # Atomic accumulator — must be zeroed between autotune trials.
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _tpch_q6_kernel(
    price_ptr, discount_ptr, quantity_ptr, shipdate_ptr,
    date_lo, date_hi,
    # Float thresholds passed via fp64 tensor to avoid Triton's
    # implicit fp32 cast on Python float scalars.
    thresh_ptr,
    out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    disc_lo = tl.load(thresh_ptr)
    disc_hi = tl.load(thresh_ptr + 1)
    qty_hi  = tl.load(thresh_ptr + 2)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=qty_hi)

    keep = (
        mask
        & (shipdate >= date_lo) & (shipdate < date_hi)
        & (discount >= disc_lo) & (discount <= disc_hi)
        & (quantity < qty_hi)
    )

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    revenue = tl.where(keep, price * discount, 0.0)
    tl.atomic_add(out_ptr, tl.sum(revenue))


def tpch_q6(df, start_date="1994-01-01", end_date="1995-01-01",
                    disc_lo=0.05, disc_hi=0.07, qty_hi=24.0):
    """Run TPC-H Q6 via the fused Triton kernel. Returns revenue as float."""
    price, discount, quantity, shipdate, date_lo, date_hi = _q6_prepare(
        df, start_date, end_date,
    )
    n = len(df)
    out = torch.zeros(1, dtype=torch.float64, device=price.device)
    # Pack float thresholds as fp64 tensor — Python float scalars would
    # be inferred as fp32 by Triton, causing silent precision mismatch.
    thresh = torch.tensor([disc_lo, disc_hi, qty_hi],
                          dtype=torch.float64, device=price.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _tpch_q6_kernel[grid](
        price, discount, quantity, shipdate,
        date_lo, date_hi, thresh, out, n,
    )
    return out.item()


# ---------------------------------------------------------------------------
# FastFrame integration
# ---------------------------------------------------------------------------
# Plan signature:  filter(l_shipdate) -> assign -> agg(sum)
#
# Usage:
#   ff = FastFrame(lineitem_df)
#   result = (ff
#       .query("l_shipdate >= '1994-01-01' and l_shipdate < '1995-01-01' "
#              "and l_discount >= 0.05 and l_discount <= 0.07 "
#              "and l_quantity < 24")
#       .assign(revenue=lambda df: df.l_extendedprice * df.l_discount)
#       .agg(revenue=('revenue', 'sum'))
#       .collect()
#   )

_COND_RE = _re.compile(
    r"(\w+)\s*(>=|<=|<|>)\s*(?:'([^']+)'|@(\w+)|(\S+))"
)


def _parse_q6_filters(query_str, local_dict=None):
    """Parse compound Q6 filter string -> (start_date, end_date, disc_lo, disc_hi, qty_hi)."""
    local_dict = local_dict or {}
    start_date = end_date = disc_lo = disc_hi = qty_hi = None

    for col, op, str_val, var_name, num_val in _COND_RE.findall(query_str):
        val = str_val or (local_dict[var_name] if var_name else num_val)
        if col == "l_shipdate":
            if op == ">=": start_date = str(val)
            elif op == "<": end_date = str(val)
        elif col == "l_discount":
            if op == ">=": disc_lo = float(val)
            elif op == "<=": disc_hi = float(val)
        elif col == "l_quantity" and op == "<":
            qty_hi = float(val)

    return start_date, end_date, disc_lo, disc_hi, qty_hi


@register_kernel("filter(l_shipdate) -> assign -> agg(sum)")
def tpch_q6_fastframe(df, plan):
    filter_step = plan._steps[0]
    local_dict = filter_step.kwargs.get("local_dict", {})
    params = _parse_q6_filters(filter_step.query_str, local_dict)
    return cudf.DataFrame({"revenue": [tpch_q6(df, *params)]})
