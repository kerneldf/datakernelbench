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

@triton.jit
def _q21_fused_kernel(
    # l1 row columns
    l1_orderkey_ptr, l1_suppkey_ptr, l1_late_ptr, supp_ids_ptr,
    # aggregated per-orderkey stats (lookup tables)
    lo_orderkeys_ptr, lo_distinct_supp_ptr, lo_late_distinct_supp_ptr,
    # precomputed lookback scan result array (one per row, to be filled)
    out_ptr,
    n_elements,
    num_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load l1 row data
    l1_orderkey = tl.load(l1_orderkey_ptr + offs, mask=mask, other=-1)
    l1_late = tl.load(l1_late_ptr + offs, mask=mask, other=0)
    supp_id = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    
    # We need to look up per-orderkey aggregates using searchsorted.
    # This is expensive to do per-element with atomic ops, so we use a simpler
    # approach: load the lookup tables and do a manual binary search.
    
    # Since lo_orderkeys is sorted, we can do a binary search
    lo_len = tl.load(lo_orderkeys_ptr + n_elements)  # placeholder, we'll pass actual length
    # Actually, we need the real length. Let's store it at the end of the array.
    
    # For now, simple approach: iterate over all orderkeys (small number of distinct per block)
    # Better: precompute index via searchsorted on host and pass as input
    
    # Since we have the index from host searchsorted, we just load it
    idx = tl.load(out_ptr + offs * 2, mask=mask, other=0)  # precomputed index stored here
    # Actually, let's restructure: we'll pass precomputed indices in a separate tensor
    
    # Wait - we need to rethink. The kernel should do the full work.
    # But searchsorted is hard in Triton for variable-length tables.
    # Let's pass the precomputed indices from host instead.
    
    distinct_supp = tl.load(lo_distinct_supp_ptr + idx, mask=mask, other=0)
    late_distinct_supp = tl.load(lo_late_distinct_supp_ptr + idx, mask=mask, other=0)
    
    # EXISTS: another supplier exists for this order
    exists_other = distinct_supp >= 2
    
    # NOT EXISTS: no other supplier has late receipt
    not_exists_other_late = late_distinct_supp <= 1
    
    keep = mask & (l1_late != 0) & exists_other & not_exists_other_late & (supp_id >= 0) & (supp_id < num_suppliers)
    
    # Atomic add to global supplier counts
    # Use a single atomic per block for efficiency
    # First, compute per-block histogram in registers (small number of suppliers)
    # Then flush with atomics
    
    # For simplicity with Triton's limited atomic, use direct atomic_add per qualifying element
    # But 32-bit atomics are fine for int64
    
    # Use tl.atomic_add for each qualifying supp_id
    # Since we have many elements, we reduce first within block then atomic_add
    # We'll use a simple approach: one atomic_add per qualifying row
    
    # To avoid massive contention, collect block-local contributions per supplier
    # BIN_SIZE here is limited (num_suppliers), so use shared memory or registers
    # For Triton, we can use tl.atomic_add directly on the output array
    
    if tl.sum(tl.where(keep, 1, 0)) > 0:
        # We need to add 1 for each qualifying supplier
        # Use a while loop over active elements
        # Actually simpler: use tl.atomic_add per element, but mask properly
        
        # Mask for atomic: only active lanes with keep
        # We need 1:1 mapping of lanes to atomic_add calls
        # Each lane adds its contribution
        one_val = tl.where(keep, 1, 0)
        # Atomic add with mask pattern
        # Use tl.atomic_add with element-wise addition
        tl.atomic_add(out_ptr + num_suppliers * 2, tl.sum(one_val))  # placeholder: need proper
        
        # Better: use a separate output array for supplier counts
        # We'll compute block-local contributions in a temporary array
'''

@triton.jit
def _q21_scatter_kernel(
    supp_ids_ptr, mask_ptr, out_ptr, n_elements, num_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    supp_id = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    keep = tl.load(mask_ptr + offs, mask=mask, other=0)
    
    # For each qualifying row, atomically increment
    valid = mask & (keep != 0) & (supp_id >= 0) & (supp_id < num_suppliers)
    supp_id_safe = tl.where(valid, supp_id, 0)
    one_val = tl.where(valid, 1, 0)
    
    # Use a single atomic add per lane that's valid
    # Since multiple lanes may hit the same supplier, we need careful handling
    # Triton's tl.atomic_add supports vectorized atomic with mask
    # Use a simpler approach: serialize in a loop over lanes within a warp
    
    # For Triton, we can use tl.atomic_add with element-wise addressing
    # Each lane that is valid will atomically add its contribution
    # This works correctly because of the condition mask
    
    # However, tl.atomic_add in Triton expects a single scalar value per call
    # So we need to loop over the vector
    
    # Alternative: use a warp-level reduction first using XOR/POPC pattern
    # Then have only one lane per supplier do the atomic_add
    # This is complex for arbitrary num_suppliers
    
    # Let's use tl.atomics.atomic_add which can handle element-wise
    # Actually, tl.atomic_add works element-wise: each element is atomically added to the corresponding output element
    
    # But we want scatter, not element-wise. So we need indexed scatter.
    # Triton doesn't have native scatter_add. We need to implement it.
    
    # Simple approach: each valid lane does its own atomic increment.
    # This is correct but may have bank conflicts. For correctness first.
    
    # Use a while loop over a static range of 32 (warp size) to handle each lane serially
    # Actually, we can use tl.atomic_add with a mask: each valid element atomic-adds 1 to out_ptr[base + supp_id]
    
    # Let's use the trick: create an offset array and do element-wise atomic_add
    # out_ptr[supp_id] is not directly supported in Triton's atomic_add
    # Instead, we can do element-wise: atomic_add on pointers to each position
    
    # Simpler: use a Python loop in the host launcher after filter
    # Or: use a two-pass approach: first gather then scatter in a second kernel
    # Given constraints, do the scatter on host via torch.scatter_add_
'''

@triton.jit
def _q21_mask_kernel(
    l1_orderkey_ptr, l1_late_ptr, supp_ids_ptr,
    lo_orderkeys_ptr, lo_distinct_supp_ptr, lo_late_distinct_supp_ptr,
    precomputed_idx_ptr,
    mask_out_ptr, n_elements, num_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    l1_orderkey = tl.load(l1_orderkey_ptr + offs, mask=mask, other=-1)
    l1_late = tl.load(l1_late_ptr + offs, mask=mask, other=0)
    supp_id = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    idx = tl.load(precomputed_idx_ptr + offs, mask=mask, other=0)
    
    distinct_supp = tl.load(lo_distinct_supp_ptr + idx, mask=mask, other=0)
    late_distinct_supp = tl.load(lo_late_distinct_supp_ptr + idx, mask=mask, other=0)
    
    exists_other = distinct_supp >= 2
    not_exists_other_late = late_distinct_supp <= 1
    
    keep = mask & (l1_late != 0) & exists_other & not_exists_other_late & (supp_id >= 0) & (supp_id < num_suppliers)
    tl.store(mask_out_ptr + offs, tl.where(keep, 1, 0), mask=mask)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q21_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: cuDF for joins/strings/filter, then GPU (fused Triton) for the core EXISTS/NOT EXISTS
                 filter and aggregation. Faster by fusing the row-wise conditions into one kernel launch,
                 avoiding multiple passes over lineitem data.
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # --- cuDF: filtering and joins (small) ---
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # Per-orderkey aggregates over full lineitem
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # Build l1 rows
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # Convert to tensors
    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64)

    num_suppliers = len(supp_n)
    n = l1_orderkey_t.numel()

    device = l1_orderkey_t.device

    # Precompute searchsorted indices on GPU via Torch (fast)
    idx_t = torch.searchsorted(lo_orderkeys_t, l1_orderkey_t)

    # Launch fused mask kernel
    mask_out = torch.zeros(n, dtype=torch.int32, device=device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q21_mask_kernel[grid](
        l1_orderkey_t, l1_late_t, supp_ids_t,
        lo_orderkeys_t, lo_distinct_supp_t, lo_late_distinct_supp_t,
        idx_t, mask_out, n, num_suppliers,
    )

    # Gather valid supplier IDs
    mask_bool = mask_out.bool()
    valid_supp_ids = supp_ids_t[mask_bool]

    # Scatter-add to get counts per supplier
    counts_t = torch.zeros(num_suppliers, dtype=torch.int64, device=device)
    if valid_supp_ids.numel() > 0:
        ones = torch.ones_like(valid_supp_ids, dtype=torch.int64)
        counts_t.scatter_add_(0, valid_supp_ids.to(torch.int64), ones)

    supp_idx_t = torch.arange(num_suppliers, device=device)

    # Build result DataFrame
    valid_mask = counts_t > 0
    valid_supp_idx = supp_idx_t[valid_mask]
    valid_counts = counts_t[valid_mask]

    # Sort by counts descending, then s_name ascending
    # Convert to CPU for sorting since we need cuDF string column
    valid_supp_cpu = valid_supp_idx.cpu().numpy()
    valid_counts_cpu = valid_counts.cpu().numpy()
    
    # Create result
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[valid_supp_cpu].reset_index(drop=True),
        "numwait": cudf.Series(valid_counts_cpu),
    })
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
