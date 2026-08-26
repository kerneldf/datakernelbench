import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk at import time
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Phase 1: fused filter + project + per-group scatter-accumulate
#
# For TPC-H Q1 we have ~6 groups (returnflag x linestatus).
# Encoding: group = rf_code * 256 + ls_code  (both small categoricals).
# We pre-count the unique groups on the host and pass n_groups.
# Each Triton block accumulates into shared accumulators (n_groups * 5 f64
# slots) and flushes to global output with atomic_add.
#
# Memory-bound analysis: ~60 M rows × 7 columns × 8 bytes ≈ 3.4 GB read.
# At 3.35 TB/s that's ~1 ms theoretical lower-bound.
# Fusion reduces it to ONE pass (vs 7+ eager passes in reference).
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_sum_qty", "out_sum_price", "out_sum_disc_price",
                   "out_sum_charge", "out_sum_disc", "out_count"],
)
@triton.jit
def _q1_fused_kernel(
    rf_ptr,          # int32  returnflag code
    ls_ptr,          # int32  linestatus code
    qty_ptr,         # f64    l_quantity
    price_ptr,       # f64    l_extendedprice
    disc_ptr,        # f64    l_discount
    tax_ptr,         # f64    l_tax
    date_ptr,        # int32  shipdate days
    date_hi,         # int32  upper bound (inclusive)
    # output arrays indexed by group_key = rf_code * 256 + ls_code
    # host guarantees they are zero-initialized (autotune reset_to_zero)
    out_sum_qty,
    out_sum_price,
    out_sum_disc_price,
    out_sum_charge,
    out_sum_disc,
    out_count,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # --- Filter column (cheapest) ---
    date = tl.load(date_ptr + offs, mask=mask, other=date_hi + 1)
    keep = mask & (date <= date_hi)

    # --- Load group keys (int32) ---
    rf = tl.load(rf_ptr + offs, mask=keep, other=0)
    ls = tl.load(ls_ptr + offs, mask=keep, other=0)
    gk = rf * 256 + ls  # group key, small integer

    # --- Load numeric columns only for kept rows ---
    qty   = tl.load(qty_ptr   + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc  = tl.load(disc_ptr  + offs, mask=keep, other=0.0)
    tax   = tl.load(tax_ptr   + offs, mask=keep, other=0.0)

    # --- Project ---
    one_minus_disc = 1.0 - disc
    disc_price = price * one_minus_disc
    charge     = disc_price * (1.0 + tax)

    # --- Accumulate per unique group via atomic_add on output arrays ---
    # gk is the flat index into output buffers (size = max_key = rf_max*256+ls_max)
    # We scatter each kept lane.  tl.atomic_add supports vector indices.
    tl.atomic_add(out_sum_qty        + gk, tl.where(keep, qty,        0.0))
    tl.atomic_add(out_sum_price      + gk, tl.where(keep, price,      0.0))
    tl.atomic_add(out_sum_disc_price + gk, tl.where(keep, disc_price, 0.0))
    tl.atomic_add(out_sum_charge     + gk, tl.where(keep, charge,     0.0))
    tl.atomic_add(out_sum_disc       + gk, tl.where(keep, disc,       0.0))
    tl.atomic_add(out_count          + gk, tl.where(keep, 1, 0))
'''

# ---------------------------------------------------------------------------
# Load kernels from disk
# ---------------------------------------------------------------------------

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q1_triton_")
    path = os.path.join(tmpdir, "_q1_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q1_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------

def _launch_q1(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_hi_days: int,
    max_key: int = 256 * 256,  # upper bound for rf_code * 256 + ls_code
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    """
    Fused single-pass Triton kernel:
      filter (date ≤ hi) → project (disc_price, charge) → scatter-add into
      per-group accumulator arrays indexed by rf*256+ls.

    Output arrays are zero-initialised; autotune reset_to_zero ensures they
    are cleared between autotuning iterations.  After the kernel we compact
    the sparse output by finding which group keys actually have count > 0.
    """
    device = l_quantity.device
    n = l_quantity.numel()

    # Allocate flat output arrays over the key space
    out_sum_qty        = torch.zeros(max_key, dtype=torch.float64, device=device)
    out_sum_price      = torch.zeros(max_key, dtype=torch.float64, device=device)
    out_sum_disc_price = torch.zeros(max_key, dtype=torch.float64, device=device)
    out_sum_charge     = torch.zeros(max_key, dtype=torch.float64, device=device)
    out_sum_disc       = torch.zeros(max_key, dtype=torch.float64, device=device)
    out_count          = torch.zeros(max_key, dtype=torch.int64,   device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_fused_kernel[grid](
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        shipdate_hi_days,
        out_sum_qty,
        out_sum_price,
        out_sum_disc_price,
        out_sum_charge,
        out_sum_disc,
        out_count,
        n,
    )

    # --- Compact: keep only keys that have at least one row ---
    active = (out_count > 0).nonzero(as_tuple=True)[0]   # 1-D indices of active groups

    # Sort active group keys (already sorted by key value = rf*256+ls which
    # matches the ORDER BY rf, ls since rf is the high byte)
    sorted_idx = torch.argsort(active)
    active = active[sorted_idx]

    unique_keys = active  # shape: (n_groups,)
    rf_out   = (unique_keys // 256).to(torch.int64)
    ls_out   = (unique_keys %  256).to(torch.int64)

    sum_qty        = out_sum_qty       [active]
    sum_base_price = out_sum_price     [active]
    sum_disc_price = out_sum_disc_price[active]
    sum_charge     = out_sum_charge    [active]
    sum_disc       = out_sum_disc      [active]
    count_order    = out_count         [active]

    count_f  = count_order.to(torch.float64)
    avg_qty   = sum_qty        / count_f
    avg_price = sum_base_price / count_f
    avg_disc  = sum_disc       / count_f

    # Final sort by key (active is already ascending since nonzero preserves order
    # and argsort kept it, but double-check with argsort on unique_keys)
    order = torch.argsort(unique_keys)
    return (
        rf_out        [order],
        ls_out        [order],
        sum_qty       [order],
        sum_base_price[order],
        sum_disc_price[order],
        sum_charge    [order],
        avg_qty       [order],
        avg_price     [order],
        avg_disc      [order],
        count_order   [order],
    )


# ---------------------------------------------------------------------------
# Public _query_core – same signature as reference
# ---------------------------------------------------------------------------

def _query_core(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_hi_days: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    """
    Optimised hot path for TPC-H Q1.

    Runs WHERE (date ≤ hi), GROUP BY (rf, ls), SUM / AVG / COUNT in a single
    fused Triton pass (memory-bound: one HBM scan vs 7+ eager passes in
    reference).  Atomics scatter into a small per-group flat buffer (≤ 65 536
    entries) that fits in L2.

    Faster than reference because:
    * One kernel launch reads each column once (vs filter-then-index per agg).
    * No intermediate boolean mask materialisation on HBM.
    * Numeric projections (disc_price, charge) computed in registers.
    * Output buffer is tiny (6 groups × 6 scalars) → L2 resident for atomics.
    """
    return _launch_q1(
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        shipdate_hi_days,
    )


# ---------------------------------------------------------------------------
# run_query – verbatim from reference
# ---------------------------------------------------------------------------

def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    Description: TPC-H Q1 pricing summary report aggregated by return flag and line status.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]

    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode string columns l_returnflag, l_linestatus to integer codes (single-char strings).
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    # Use categorical codes for encoding
    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

    l_returnflag_code_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    l_linestatus_code_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())

    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    (
        rf_out, ls_out, sum_qty, sum_base_price, sum_disc_price,
        sum_charge, avg_qty, avg_price, avg_disc, count_order,
    ) = _query_core(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
    )

    # Decode category codes back to strings
    rf_out_host = rf_out.cpu().tolist()
    ls_out_host = ls_out.cpu().tolist()
    rf_strs = [rf_categories[i] for i in rf_out_host]
    ls_strs = [ls_categories[i] for i in ls_out_host]

    return cudf.DataFrame({
        "l_returnflag": cudf.Series(rf_strs),
        "l_linestatus": cudf.Series(ls_strs),
        "sum_qty": sum_qty,
        "sum_base_price": sum_base_price,
        "sum_disc_price": sum_disc_price,
        "sum_charge": sum_charge,
        "avg_qty": avg_qty,
        "avg_price": avg_price,
        "avg_disc": avg_disc,
        "count_order": count_order,
    })
