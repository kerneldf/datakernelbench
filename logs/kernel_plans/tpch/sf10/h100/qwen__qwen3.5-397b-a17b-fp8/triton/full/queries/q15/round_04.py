import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q15_kernel(
    shipdate_ptr,
    price_ptr,
    disc_ptr,
    supp_ptr,
    totals_ptr,
    date_lo,
    date_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr = 4096,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load all columns
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    supp = tl.load(supp_ptr + offs, mask=mask, other=0)
    
    # Date filter predicate
    date_ok = (shipdate >= date_lo) & (shipdate < date_hi)
    
    # Revenue calculation
    revenue = price * (1.0 - disc)
    
    # Only accumulate valid revenues (supplier key 1..N, use as direct index)
    # Subtract 1 for 0-based indexing
    idx = supp - 1
    valid = date_ok & (supp > 0)
    
    rev_val = tl.where(valid, revenue, 0.0)
    safe_idx = tl.where(valid, idx, 0)
    
    tl.atomic_add(totals_ptr + safe_idx, rev_val)
'''

_KERNEL_MODULE = None

def _load_kernels():
    global _KERNEL_MODULE
    if _KERNEL_MODULE is not None:
        return _KERNEL_MODULE
    
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path = os.path.join(tmpdir, "_q15_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q15_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    
    # Force compilation at import time
    device = torch.cuda.current_device()
    dummy_shipdate = torch.zeros(4096, dtype=torch.int32, device=device)
    dummy_price = torch.zeros(4096, dtype=torch.float64, device=device)
    dummy_disc = torch.zeros(4096, dtype=torch.float64, device=device)
    dummy_supp = torch.zeros(4096, dtype=torch.int64, device=device)
    dummy_totals = torch.zeros(100000, dtype=torch.float64, device=device)
    
    mod._q15_kernel[(1,)](
        dummy_shipdate, dummy_price, dummy_disc, dummy_supp, dummy_totals,
        0, 0, 4096, BLOCK_SIZE=4096
    )
    torch.cuda.synchronize()
    
    _KERNEL_MODULE = mod
    return mod

_K = _load_kernels()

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
    Description: 
      TPC-H Q15 optimized with fused Triton kernel.
      - Single kernel pass: filter by date, compute revenue, aggregate per supplier
      - Direct indexing (suppkey 1..N maps to index 0..N-1)
      - Kernel pre-compiled at module import to avoid runtime compilation overhead
    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    # Date bounds in epoch days
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Load lineitem tensors (fp64 for revenue calculation)
    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    
    # Load supplier tensors
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)
    n_sup = s_suppkey_t.numel()
    
    # Sort supplier keys for dense indexing and final ordering
    sorted_keys, sort_indices = torch.sort(s_suppkey_t)
    
    # Accumulator for revenue per supplier (1-based keys -> 0-based index)
    totals = torch.zeros(n_sup + 1, dtype=torch.float64, device=s_suppkey_t.device)
    
    n_elements = l_suppkey_t.numel()
    grid = (triton.cdiv(n_elements, 4096),)
    
    _K._q15_kernel[grid](
        l_shipdate_days_t,
        l_price_t,
        l_disc_t,
        l_suppkey_t,
        totals,
        shipdate_lo_days,
        shipdate_hi_days,
        n_elements,
        BLOCK_SIZE=4096,
    )
    
    # Use only first n_sup entries (1-based keys)
    totals_sup = totals[1:n_sup+1]
    
    # Find max revenue (only among suppliers with revenue > 0)
    max_rev = totals_sup.max()
    
    if max_rev <= 0.0:
        return cudf.DataFrame({
            "s_suppkey": cudf.Series([], dtype="int64"),
            "s_name": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "total_revenue": cudf.Series([], dtype="float64"),
        })

    # Select suppliers with max revenue
    sel_mask = (totals_sup == max_rev) & (totals_sup > 0.0)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    
    # Map to sorted keys (sel_idx is 0-based into totals_sup)
    sel_keys = sorted_keys[sel_idx]
    
    # Map to original supplier indices for string column gathering
    sel_orig_idx = sort_indices[sel_idx]
    sel_orig_idx_series = cudf.Series(sel_orig_idx)
    supplier_sel = df_supplier.iloc[sel_orig_idx_series].reset_index(drop=True)
    
    return cudf.DataFrame({
        "s_suppkey": cudf.Series(sel_keys.cpu().numpy()),
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(totals_sup[sel_idx].cpu().numpy()),
    })
