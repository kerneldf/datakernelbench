import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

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
)
@triton.jit
def _filter_project_kernel(
    suppkey_ptr, price_ptr, discount_ptr, shipdate_ptr,
    date_lo, date_hi,
    out_suppkey_ptr, out_revenue_ptr, out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)
    
    # Count valid
    valid_count = tl.sum(keep.to(tl.int32))
    
    # Compute prefix sums within block
    prefix = tl.cumsum(keep.to(tl.int32), axis=0)
    base = tl.atomic_add(out_count_ptr, valid_count.to(tl.int64))
    
    # Compute write positions: base + prefix - 1
    write_pos = base + prefix - 1
    
    # Load and project
    suppkey = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    revenue = price * (1.0 - discount)
    
    # Scatter valid elements
    tl.store(out_suppkey_ptr + write_pos, suppkey, mask=keep)
    tl.store(out_revenue_ptr + write_pos, revenue, mask=keep)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _filter_and_project_triton(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused filter and project using Triton kernel.
    Single GPU pass to select rows matching date window and compute revenue.
    Returns (suppkey, revenue) tensors for valid rows.
    """
    n = l_suppkey.numel()
    
    # Allocate output with upper bound (all rows could match)
    out_suppkey = torch.empty(n, dtype=torch.int64, device=l_suppkey.device)
    out_revenue = torch.empty(n, dtype=torch.float64, device=l_suppkey.device)
    out_count = torch.zeros(1, dtype=torch.int64, device=l_suppkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._filter_project_kernel[grid](
        l_suppkey, l_extendedprice, l_discount, l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days,
        out_suppkey, out_revenue, out_count,
        n,
        BLOCK_SIZE=1024,  # will be overridden by autotune
    )
    
    count = out_count.item()
    return out_suppkey[:count], out_revenue[:count]


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1996-01-01",
    shipdate_hi: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q15
      WITH revenue AS (
        SELECT l_suppkey AS supplier_no,
               SUM(l_extendedprice * (1 - l_discount)) AS total_revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '1996-01-01' AND l_shipdate < DATE '1996-04-01'
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;
    
    Description: Uses a fused Triton kernel for the filter+projection step (memory-bound scan),
    then cuDF for the groupby and join. The kernel avoids multiple cuDF column passes.
    
    Params:
      tables: dict of cudf DataFrames with keys 'lineitem' and 'supplier'
      shipdate_lo: inclusive lower bound shipdate (default "1996-01-01")
      shipdate_hi: exclusive upper bound shipdate (default "1996-04-01")
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Convert to GPU tensors
    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    # Fused filter + project using Triton
    suppkey_f, revenue_f = _filter_and_project_triton(
        l_suppkey_t, l_price_t, l_disc_t, l_shipdate_days_t,
        shipdate_lo_days, shipdate_hi_days,
    )

    # Now do group-by using scatter_add (same as reference but on filtered data)
    if suppkey_f.numel() == 0:
        # No matching rows - return empty result
        return cudf.DataFrame(columns=["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"])
    
    # Group-by supplier_no using the supplier table's s_suppkey as domain
    sorted_s, sort_idx = torch.sort(s_suppkey_t)
    pos = torch.searchsorted(sorted_s, suppkey_f)
    valid = (pos < sorted_s.numel()) & (sorted_s[pos.clamp(max=sorted_s.numel() - 1)] == suppkey_f)
    pos = pos[valid]
    revenue_f = revenue_f[valid]
    
    if pos.numel() == 0:
        return cudf.DataFrame(columns=["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"])
    
    # Scatter-sum into per-supplier accumulator
    n_sup = s_suppkey_t.numel()
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=s_suppkey_t.device)
    totals_sorted.scatter_add_(0, pos, revenue_f)
    
    # Unsort back to original order
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted
    
    # Track which suppliers have revenue
    present = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey_t.device)
    present_sorted = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey_t.device)
    present_sorted.scatter_(0, pos, torch.ones_like(pos, dtype=torch.bool))
    present[sort_idx] = present_sorted
    
    # Find max revenue among present suppliers
    max_rev = totals[present].max()
    
    # Select suppliers with max revenue
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    
    if sel_idx.numel() == 0:
        return cudf.DataFrame(columns=["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"])
    
    # Order by s_suppkey
    sel_keys = s_suppkey_t[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]
    
    sel_idx_series = cudf.Series(sel_idx)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)
    
    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(totals[sel_idx]),
    })
