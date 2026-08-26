import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q15_filter_kernel(
    l_suppkey_ptr, l_price_ptr, l_disc_ptr, l_shipdate_ptr,
    shipdate_lo, shipdate_hi,
    out_suppkey_ptr, out_revenue_ptr, out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=shipdate_hi)
    keep = (shipdate >= shipdate_lo) & (shipdate < shipdate_hi) & mask

    num_keep = tl.sum(tl.where(keep, 1, 0))
    if num_keep > 0:
        suppkey = tl.load(l_suppkey_ptr + offs, mask=keep, other=-1)
        price = tl.load(l_price_ptr + offs, mask=keep, other=0.0)
        disc = tl.load(l_disc_ptr + offs, mask=keep, other=0.0)
        revenue = price * (1.0 - disc)
        
        base = tl.atomic_add(out_count_ptr + 0, num_keep)
        
        tl.store(out_suppkey_ptr + base + tl.arange(0, BLOCK_SIZE), suppkey, mask=keep)
        tl.store(out_revenue_ptr + base + tl.arange(0, BLOCK_SIZE), revenue, mask=keep)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path = os.path.join(tmpdir, "_q15_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q15_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = l_suppkey.numel()
    device = l_suppkey.device
    
    # First pass: filter and pack results
    max_filtered = n  # upper bound
    out_suppkey = torch.zeros(max_filtered, dtype=torch.int64, device=device)
    out_revenue = torch.zeros(max_filtered, dtype=torch.float64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    
    BLOCK_SIZE = 4096
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    
    _K._q15_filter_kernel[grid](
        l_suppkey, l_extendedprice, l_discount, l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days,
        out_suppkey, out_revenue, out_count,
        n,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    n_filtered = out_count.item()
    filtered_suppkey = out_suppkey[:n_filtered]
    filtered_revenue = out_revenue[:n_filtered]
    
    # Group by using scatter_add on supplier keys (direct index since supplier keys are contiguous)
    n_sup = s_suppkey.numel()
    totals = torch.zeros(n_sup, dtype=torch.float64, device=device)
    present = torch.zeros(n_sup, dtype=torch.bool, device=device)
    
    # Simple hash: use supplier key as index (assuming contiguous, small range)
    supp_min = s_suppkey.min().item()
    supp_max = s_suppkey.max().item()
    
    if supp_max - supp_min + 1 == n_sup and (s_suppkey == torch.arange(supp_min, supp_min + n_sup, device=device)).all():
        # Direct indexing
        indices = filtered_suppkey - supp_min
        totals.scatter_add_(0, indices, filtered_revenue)
        present.scatter_(0, indices, torch.ones_like(indices, dtype=torch.bool))
    else:
        # Use searchsorted for general case
        sorted_s, sort_idx = torch.sort(s_suppkey)
        pos = torch.searchsorted(sorted_s, filtered_suppkey)
        valid = (pos < n_sup) & (sorted_s[pos.clamp(max=n_sup-1)] == filtered_suppkey)
        pos = pos[valid]
        rev = filtered_revenue[valid]
        totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=device)
        totals_sorted.scatter_add_(0, pos, rev)
        present_sorted = torch.zeros(n_sup, dtype=torch.bool, device=device)
        present_sorted.scatter_(0, pos, torch.ones_like(pos, dtype=torch.bool))
        totals = torch.empty_like(totals_sorted)
        totals[sort_idx] = totals_sorted
        present = torch.empty_like(present_sorted)
        present[sort_idx] = present_sorted
    
    if present.any():
        max_rev = totals[present].max()
    else:
        max_rev = torch.tensor(0.0, dtype=torch.float64, device=device)
    
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    
    if sel_idx.numel() == 0:
        return (torch.zeros(0, dtype=torch.int64, device=device),
                torch.zeros(0, dtype=torch.int64, device=device),
                torch.zeros(0, dtype=torch.float64, device=device))
    
    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]
    
    return sel_idx, s_suppkey[sel_idx], totals[sel_idx]


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1996-01-01",
    shipdate_hi: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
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
    Description: TPC-H Q15 — find supplier(s) with the top revenue in a given quarter.
    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    sel_idx_t, sel_keys_t, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
