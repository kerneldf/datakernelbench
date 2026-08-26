import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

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
    reset_to_zero=["sum_qty_ptr", "sum_price_ptr", "sum_disc_price_ptr", 
                   "sum_charge_ptr", "sum_disc_ptr", "count_ptr"],
)
@triton.jit
def _q1_fused_kernel(
    rf_ptr, ls_ptr, qty_ptr, price_ptr, disc_ptr, tax_ptr, shipdate_ptr,
    date_hi, out_rf_ptr, out_ls_ptr,
    sum_qty_ptr, sum_price_ptr, sum_disc_price_ptr, sum_charge_ptr, sum_disc_ptr, count_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + aggregate kernel for TPC-H Q1.
    
    Strategy:
    1. Load shipdate and apply filter (memory-bound: one pass over data)
    2. Conditionally load numeric columns only for matching rows
    3. Compute projections (disc_price, charge) in registers
    4. Group by (rf, ls) using atomic_add to global accumulators
    
    This avoids:
    - Multiple cuDF/eager passes over lineitem
    - Temporary mask buffers
    - Python scatter_sum overhead
    
    Correctness: atomic_add with float64 accumulators; reset_to_zero ensures clean slate.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load filter column (shipdate) first; use safe other so OOB lanes fail predicate
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi + 1)
    keep = mask & (shipdate <= date_hi)
    
    # Conditionally load categorical codes and numeric columns only if keep
    rf = tl.load(rf_ptr + offs, mask=keep, other=0)
    ls = tl.load(ls_ptr + offs, mask=keep, other=0)
    qty = tl.load(qty_ptr + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)
    
    # Compute projections in registers
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)
    
    # Encode group key: rf * 256 + ls (both categorical codes fit in int32)
    group_key = rf.to(tl.int64) * 256 + ls.to(tl.int64)
    
    # Atomic add to global accumulators per group (each lane writes independently)
    # For small group spaces (up to ~65k), direct indexing is feasible.
    # Here we use a simple approach: accumulate into per-group slots.
    # Since group space is small (at most 4*4=16 combos in practice), 
    # we can use tl.atomic_add with the group_key as offset.
    
    idx = tl.where(keep, group_key, 0)
    
    # Atomic adds to output arrays indexed by group_key
    tl.atomic_add(sum_qty_ptr + idx, tl.where(keep, qty, 0.0))
    tl.atomic_add(sum_price_ptr + idx, tl.where(keep, price, 0.0))
    tl.atomic_add(sum_disc_price_ptr + idx, tl.where(keep, disc_price, 0.0))
    tl.atomic_add(sum_charge_ptr + idx, tl.where(keep, charge, 0.0))
    tl.atomic_add(sum_disc_ptr + idx, tl.where(keep, disc, 0.0))
    tl.atomic_add(count_ptr + idx, tl.where(keep, 1, 0))
'''

def _load_kernels():
    """Load Triton kernels from source string via tempfile."""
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
    TPC-H Q1 aggregation (core compute).
    
    Optimization: Triton fused kernel replaces reference eager path.
    - Single kernel launch covers filter + projection + atomic aggregation
    - Avoids multiple cuDF passes and Python scatter_sum overhead
    - One pass over lineitem; conditional loads reduce bandwidth for low selectivity
    - Accumulates into small fixed output array (max ~65k groups, typically <<100)
    
    Returns: (rf_codes, ls_codes, sum_qty, sum_base_price, sum_disc_price,
              sum_charge, avg_qty, avg_price, avg_disc, count_order)
    """
    device = l_quantity.device
    n = l_quantity.numel()
    
    # Max possible groups: 256 * 256 (all combos of rf and ls codes)
    # In practice, TPC-H lineitem has ~4-16 unique combos
    max_groups = 65536
    
    # Output accumulators (indexed by group_key = rf * 256 + ls)
    sum_qty_out = torch.zeros(max_groups, dtype=torch.float64, device=device)
    sum_price_out = torch.zeros(max_groups, dtype=torch.float64, device=device)
    sum_disc_price_out = torch.zeros(max_groups, dtype=torch.float64, device=device)
    sum_charge_out = torch.zeros(max_groups, dtype=torch.float64, device=device)
    sum_disc_out = torch.zeros(max_groups, dtype=torch.float64, device=device)
    count_out = torch.zeros(max_groups, dtype=torch.int64, device=device)
    
    # Dummy output for rf/ls (not used in kernel, but kept for API consistency)
    out_rf = torch.zeros(max_groups, dtype=torch.int64, device=device)
    out_ls = torch.zeros(max_groups, dtype=torch.int64, device=device)
    
    # Launch fused kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_fused_kernel[grid](
        l_returnflag_code, l_linestatus_code, l_quantity, l_extendedprice,
        l_discount, l_tax, l_shipdate_days,
        shipdate_hi_days,
        out_rf, out_ls,
        sum_qty_out, sum_price_out, sum_disc_price_out, sum_charge_out, sum_disc_out, count_out,
        n,
    )
    
    # Post-kernel: find non-zero groups and extract results
    # Count how many groups are non-empty
    non_empty_mask = count_out > 0
    non_empty_indices = torch.where(non_empty_mask)[0]
    n_groups = non_empty_indices.numel()
    
    if n_groups == 0:
        # No matching rows
        return (
            torch.tensor([], dtype=torch.int64, device=device),
            torch.tensor([], dtype=torch.int64, device=device),
            torch.tensor([], dtype=torch.float64, device=device),
            torch.tensor([], dtype=torch.float64, device=device),
            torch.tensor([], dtype=torch.float64, device=device),
            torch.tensor([], dtype=torch.float64, device=device),
            torch.tensor([], dtype=torch.float64, device=device),
            torch.tensor([], dtype=torch.float64, device=device),
            torch.tensor([], dtype=torch.float64, device=device),
            torch.tensor([], dtype=torch.int64, device=device),
        )
    
    # Extract non-empty groups
    group_keys = non_empty_indices
    rf_out = (group_keys // 256).to(torch.int64)
    ls_out = (group_keys % 256).to(torch.int64)
    
    sum_qty = sum_qty_out[group_keys]
    sum_price = sum_price_out[group_keys]
    sum_disc_price = sum_disc_price_out[group_keys]
    sum_charge = sum_charge_out[group_keys]
    sum_disc = sum_disc_out[group_keys]
    count_order = count_out[group_keys]
    
    # Compute averages
    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_price / count_f
    avg_disc = sum_disc / count_f
    
    # Sort by (rf, ls)
    sort_key = rf_out * 256 + ls_out
    sort_order = torch.argsort(sort_key)
    
    return (
        rf_out[sort_order],
        ls_out[sort_order],
        sum_qty[sort_order],
        sum_price[sort_order],
        sum_disc_price[sort_order],
        sum_charge[sort_order],
        avg_qty[sort_order],
        avg_price[sort_order],
        avg_disc[sort_order],
        count_order[sort_order],
    )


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
