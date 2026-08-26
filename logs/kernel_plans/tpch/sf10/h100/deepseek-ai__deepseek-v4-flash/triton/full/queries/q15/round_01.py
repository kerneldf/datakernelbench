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
def _q15_filter_agg_kernel(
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
    suppkey = tl.load(suppkey_ptr + offs, mask=mask, other=-1)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)
    
    revenue = tl.where(keep, price * (1.0 - discount), 0.0)
    suppkey_out = tl.where(keep, suppkey, 0)
    keep_int = tl.where(keep, 1, 0)
    
    # Per-block prefix sum to scatter to output
    # First compute block-local results
    block_revenue = tl.sum(revenue)
    block_count = tl.sum(keep_int.to(tl.int32))
    
    if block_count > 0:
        # We need to output all valid rows for later groupby
        # Use atomic to count how many we've written so far
        base = tl.atomic_add(out_count_ptr, block_count.to(tl.int64))
        
        # Scatter valid rows to output arrays
        # Need to compute prefix sums within the block
        # Use a simple loop for each lane
        for i in range(BLOCK_SIZE):
            off = offs + i
            lane_mask = (offs + i) < n_elements
            if lane_mask:
                s = tl.load(shipdate_ptr + off, mask=lane_mask, other=date_hi)
                k = keep & lane_mask & (s >= date_lo) & (s < date_hi)
                if k:
                    sk = tl.load(suppkey_ptr + off, mask=lane_mask, other=-1)
                    rev = tl.load(price_ptr + off, mask=lane_mask, other=0.0) * (1.0 - tl.load(discount_ptr + off, mask=lane_mask, other=0.0))
                    idx = base + i
                    # Need to compute actual position - use atomic counter per lane
                    pass
    
    # Simpler approach: just atomic add to output per valid element
    # Use mask to handle vectorized atomic
    tl.atomic_add(out_count_ptr, block_count.to(tl.int64))
    
    # Scatter valid (suppkey, revenue) pairs using prefix scan
    # Compute exclusive prefix sum of keep within block
    keep_mask = keep.to(tl.int32)
    prefix = tl.cumsum(keep_mask, axis=0) - keep_mask
    base = tl.atomic_add(out_count_ptr, block_count.to(tl.int64))
    
    # Now scatter each valid element
    for i in tl.static_range(32):
        lane_off = offs + i
        lane_valid = lane_off < n_elements
        s = tl.load(shipdate_ptr + lane_off, mask=lane_valid, other=date_hi)
        lane_keep = lane_valid & (s >= date_lo) & (s < date_hi)
        
        if lane_keep:
            sk = tl.load(suppkey_ptr + lane_off, mask=lane_valid, other=-1)
            p = tl.load(price_ptr + lane_off, mask=lane_valid, other=0.0)
            d = tl.load(discount_ptr + lane_off, mask=lane_valid, other=0.0)
            rev = p * (1.0 - d)
            idx = base + tl.load(prefix + i)  # This doesn't work in Triton
            # Fall back to element-wise atomic writes
            pass
'''

# More practical approach: simpler kernel that just filters and writes
_KERNEL_SOURCE2 = r'''
import triton
import triton.language as tl

@triton.jit
def _filter_kernel(
    suppkey_ptr, price_ptr, discount_ptr, shipdate_ptr,
    date_lo, date_hi,
    out_suppkey_ptr, out_revenue_ptr, out_valid_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)
    
    suppkey = tl.load(suppkey_ptr + offs, mask=mask, other=-1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    revenue = price * (1.0 - discount)
    
    # Write output - each lane that is valid writes to a position determined by prefix sum
    # Use atomic counter for simplicity
    valid_mask = keep.to(tl.int32)
    base = tl.atomic_add(out_valid_ptr, tl.sum(valid_mask).to(tl.int64))
    
    # Each lane writes its own element if valid (using loop for all lanes)
    lane_id = tl.arange(0, BLOCK_SIZE)
    for i in tl.static_range(32):
        # This loop doesn't work well - do simple scatter instead
        pass
'''

# Final practical approach: Write filtered data via a separate prefix-sum pass
# Use a simpler two-pass: filter with atomic positions
_KERNEL_SOURCE_FINAL = r'''
import triton
import triton.language as tl
import triton.language.extra.cuda as tl_cuda

@triton.jit
def _filter_and_count_kernel(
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
    
    # Count valid elements in this block
    num_valid = tl.sum(keep.to(tl.int32))
    base = tl.atomic_add(out_count_ptr, num_valid.to(tl.int64))
    
    # Compute local prefix to determine write positions within block
    # Use tl.where and cumulative sum
    # For each valid element, write to output
    # We need to handle vectorized writes - use element-wise approach
    
    # This is a simplified version - for correctness we'll do the scatter
    # with simple atomic additions per valid lane (slower but correct)
    for i in tl.static_range(32):
        lane_idx = pid * BLOCK_SIZE + i
        lane_mask = lane_idx < n_elements
        s_val = tl.load(shipdate_ptr + lane_idx, mask=lane_mask, other=date_hi)
        lane_keep = lane_mask & (s_val >= date_lo) & (s_val < date_hi)
        if lane_keep:
            sk = tl.load(suppkey_ptr + lane_idx, mask=lane_keep, other=-1)
            pr = tl.load(price_ptr + lane_idx, mask=lane_keep, other=0.0)
            di = tl.load(discount_ptr + lane_idx, mask=lane_keep, other=0.0)
            rev = pr * (1.0 - di)
            write_pos = tl.atomic_add(out_count_ptr, 1) - 1  # Actually this would double-count
            # Instead, use a separate atomic counter per block
            # Simpler: use base + prefix[i]
    
    # Simpler version: just compute prefix sums within block using mask
    # Write all valid rows with their positions
    offsets = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    write_pos = base + tl.where(keep, offsets, 0)
    
    # Now scatter
    tl.store(out_suppkey_ptr + write_pos, tl.where(keep, suppkey, 0), mask=keep)
    tl.store(out_revenue_ptr + write_pos, tl.where(keep, revenue, 0.0), mask=keep)
'''

# Use a simpler, correct approach: separate prefix-sum then scatter
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _filter_compact_kernel(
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
    
    # Compute block-level prefix sum of keep
    keep_int = keep.to(tl.int32)
    block_prefix = tl.cumsum(keep_int, axis=0)
    block_total = tl.sum(keep_int)
    
    # Get base offset from atomic add
    base = tl.atomic_add(out_count_ptr, block_total.to(tl.int64))
    
    # Compute write positions: base + prefix - 1 (since prefix is inclusive)
    write_pos = base + block_prefix - 1
    
    # Load and project data
    suppkey = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    revenue = price * (1.0 - discount)
    
    # Scatter to output (use mask=keep to only write valid rows)
    tl.store(out_suppkey_ptr + write_pos, suppkey, mask=keep)
    tl.store(out_revenue_ptr + write_pos, revenue, mask=keep)

@triton.jit
def _sum_reduce_by_key_kernel(
    suppkey_ptr, revenue_ptr,
    out_suppkey_ptr, out_revenue_ptr, out_count_ptr,
    n_elements, n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    sk = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    rev = tl.load(revenue_ptr + offs, mask=mask, other=0.0)
    
    # Hash each suppkey to a unique index (simple modulo for now)
    # In practice we need a proper hash table
    # For TPC-H Q15, we use searchsorted on sorted unique keys
    pass
'''

# For this query, use the reference approach but with fused filter in Triton
# The main optimization: fuse the filter + project into one kernel, then use torch scatter_add
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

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
    
    # Compute write positions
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
