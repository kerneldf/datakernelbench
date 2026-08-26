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
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [3, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["totals_ptr"],
)
@triton.jit
def _q15_kernel(
    shipdate_ptr,
    price_ptr,
    disc_ptr,
    supp_ptr,
    key_map_ptr,
    totals_ptr,
    date_lo,
    date_hi,
    min_key,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load columns
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    supp = tl.load(supp_ptr + offs, mask=mask, other=0)
    
    # Date filter
    date_ok = (shipdate >= date_lo) & (shipdate < date_hi)
    
    # Map suppkey to sorted index using direct lookup table
    # key_map is indexed by (supp - min_key)
    # For invalid rows (date_ok=False), we load with other=-1 to mark invalid
    idx = tl.load(key_map_ptr + (supp - min_key), mask=date_ok, other=-1)
    
    # Compute revenue
    revenue = price * (1.0 - disc)
    
    # Valid if date matches AND supplier found (idx != -1)
    valid = date_ok & (idx != -1)
    
    # Zero out revenue for invalid rows to avoid affecting sum
    rev_to_add = tl.where(valid, revenue, 0.0)
    
    # Prevent OOB on totals_ptr for invalid rows (idx=-1)
    # Point invalid rows to index 0 (harmless since rev_to_add is 0.0)
    safe_idx = tl.where(valid, idx, 0)
    
    # Atomic scatter-add
    tl.atomic_add(totals_ptr + safe_idx, rev_to_add)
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
      TPC-H Q15 optimized with Triton. 
      1. Fused filter (date), project (revenue), and aggregate (sum per supplier) in one Triton kernel.
      2. Uses a direct lookup table (key_map) for O(1) supplier index mapping instead of searchsorted per row.
      3. Post-processing finds max revenue and gathers string columns from cuDF.
    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    # Date bounds in epoch days
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Load lineitem tensors
    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    
    # Load supplier tensors
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)
    n_sup = s_suppkey_t.numel()
    
    # Sort supplier keys to create a dense index space [0, n_sup)
    # sorted_keys[i] is the i-th smallest supplier key
    # sort_indices[i] is the original row index of sorted_keys[i]
    sorted_keys, sort_indices = torch.sort(s_suppkey_t)
    
    # Create direct lookup map: key -> sorted_index
    # Supports non-zero-based keys via offset
    min_key = sorted_keys.min().item()
    max_key = sorted_keys.max().item()
    key_map_size = max_key - min_key + 1
    
    # Fallback if key range is too sparse (should not happen for TPC-H SF=10)
    if key_map_size > 100_000_000:
        raise ValueError(f"Supplier key range {key_map_size} too large for direct map.")
        
    key_map = torch.full((key_map_size,), -1, dtype=torch.int32, device=s_suppkey_t.device)
    # Map each sorted key to its position in the sorted array (0..n_sup-1)
    key_map[sorted_keys - min_key] = torch.arange(n_sup, dtype=torch.int32, device=s_suppkey_t.device)
    
    # Accumulator for revenue per sorted supplier index
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=s_suppkey_t.device)
    
    n_elements = l_suppkey_t.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    
    _K._q15_kernel[grid](
        l_shipdate_days_t,
        l_price_t,
        l_disc_t,
        l_suppkey_t,
        key_map,
        totals_sorted,
        shipdate_lo_days,
        shipdate_hi_days,
        min_key,
        n_elements,
    )
    
    # Find max revenue among suppliers that actually received revenue (totals > 0)
    # Note: totals_sorted contains 0.0 for suppliers with no matching lineitems.
    # We should only consider suppliers that appeared in the filtered lineitem.
    # However, reference logic treats 0.0 totals as not present if they weren't in lineitem.
    # Since we initialized with 0 and only added positive revenue, 0.0 implies no rows.
    # But max() over all might be 0 if no rows match date.
    # Reference: present mask.
    # We can check present by seeing if any row mapped to this index.
    # Simpler: max over totals_sorted. If max is 0, return empty.
    max_rev = totals_sorted.max()
    
    if max_rev == 0.0:
        # No revenue in period
        return cudf.DataFrame({
            "s_suppkey": cudf.Series([], dtype="int64"),
            "s_name": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "total_revenue": cudf.Series([], dtype="float64"),
        })

    # Select suppliers with max revenue
    # totals_sorted == max_rev gives boolean mask on sorted indices
    sel_mask_sorted = (totals_sorted == max_rev) & (totals_sorted > 0.0)
    sel_idx_sorted = torch.nonzero(sel_mask_sorted, as_tuple=False).squeeze(1)
    
    # These indices are into sorted_keys, so keys are already sorted
    sel_keys = sorted_keys[sel_idx_sorted]
    
    # Map back to original supplier table indices to gather strings
    sel_orig_idx = sort_indices[sel_idx_sorted]
    
    # Gather string columns from cuDF using original indices
    # sel_orig_idx is on GPU, convert to cudf index
    sel_orig_idx_series = cudf.Series(sel_orig_idx)
    supplier_sel = df_supplier.iloc[sel_orig_idx_series].reset_index(drop=True)
    
    return cudf.DataFrame({
        "s_suppkey": cudf.Series(sel_keys.cpu().numpy()),
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(totals_sorted[sel_idx_sorted].cpu().numpy()),
    })
