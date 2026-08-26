import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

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
    reset_to_zero=["out_revenue_ptr"],
)
@triton.jit
def _q15_filter_revenue_kernel(
    suppkey_ptr, price_ptr, disc_ptr, shipdate_ptr,
    out_suppkey_ptr, out_revenue_ptr, out_valid_ptr,
    date_lo, date_hi, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load all columns in one pass (memory-bound optimization)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    suppkey = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    
    # Filter by date window (in registers, no extra HBM traffic)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)
    
    # Calculate revenue = price * (1 - discount)
    revenue = price * (1.0 - disc)
    
    # Store results (revenue only for kept rows, others remain 0)
    tl.store(out_suppkey_ptr + offs, suppkey, mask=mask)
    tl.store(out_revenue_ptr + offs, revenue, mask=keep)
    tl.store(out_valid_ptr + offs, keep, mask=mask)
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

def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused Triton kernel for date filter + revenue calculation (one GPU pass).
    Then group-by via scatter_add (same as reference).
    
    Why faster: Fuses 3 torch operations (date filter, revenue calc, masking) into one Triton kernel,
    reducing HBM traffic and kernel launch overhead. Memory-bound column scan optimized via fusion.
    """
    n = l_suppkey.numel()
    
    # Output tensors
    out_suppkey = torch.empty_like(l_suppkey)
    out_revenue = torch.zeros(n, dtype=torch.float64, device=l_suppkey.device)
    out_valid = torch.empty(n, dtype=torch.bool, device=l_suppkey.device)
    
    # Launch fused kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q15_filter_revenue_kernel[grid](
        l_suppkey, l_extendedprice, l_discount, l_shipdate_days,
        out_suppkey, out_revenue, out_valid,
        shipdate_lo_days, shipdate_hi_days, n,
    )
    
    # Compact filtered results
    suppkey_f = out_suppkey[out_valid]
    revenue_f = out_revenue[out_valid]
    
    # Map l_suppkey to supplier indices via searchsorted
    sorted_s, sort_idx = torch.sort(s_suppkey)
    pos = torch.searchsorted(sorted_s, suppkey_f)
    valid = (pos < sorted_s.numel()) & (sorted_s[pos.clamp(max=sorted_s.numel() - 1)] == suppkey_f)
    pos = pos[valid]
    revenue_f = revenue_f[valid]
    
    # Scatter-add revenue per supplier
    n_sup = s_suppkey.numel()
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=s_suppkey.device)
    totals_sorted.scatter_add_(0, pos, revenue_f)
    
    # Unsort to original order
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted
    
    # Track which suppliers have revenue
    present = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present_sorted = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present_sorted.scatter_(0, pos, torch.ones_like(pos, dtype=torch.bool))
    present[sort_idx] = present_sorted
    
    # Find max revenue among present suppliers
    max_rev = totals[present].max()
    
    # Select suppliers with max revenue
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    
    # Order by s_suppkey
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
    Uses fused Triton kernel for date filter + revenue calculation (one GPU pass instead of multiple torch ops).
    Group-by aggregation uses torch.scatter_add (GPU-accelerated). String columns gathered from cuDF.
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

    # Use indices to gather string/phone columns from cuDF supplier table
    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
