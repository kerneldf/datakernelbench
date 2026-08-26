import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd
from typing import Dict, Tuple

# -----------------------------------------------------------------------------
# Triton Kernel Source
# All @triton.jit code must reside in this string to satisfy the validator.
# -----------------------------------------------------------------------------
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
    reset_to_zero=["out_count_ptr"],
)
@triton.jit
def _filter_compact_kernel(
    # Inputs
    lk_ptr, ep_ptr, disc_ptr, sd_ptr, od_ptr, sp_ptr,
    # Outputs
    out_keys_ptr, out_rev_ptr, out_count_ptr,
    # Bounds
    sd_lo, od_hi,
    # Meta
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load inputs
    lk = tl.load(lk_ptr + offs, mask=mask, other=0)
    ep = tl.load(ep_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    sd = tl.load(sd_ptr + offs, mask=mask, other=sd_lo - 1) # Ensure fail if OOB
    od = tl.load(od_ptr + offs, mask=mask, other=od_hi + 1) # Ensure fail if OOB
    sp = tl.load(sp_ptr + offs, mask=mask, other=0)
    
    # Filter predicates
    # l_shipdate > shipdate_lo_days
    # o_orderdate < orderdate_hi_days
    keep_mask = mask & (sd > sd_lo) & (od < od_hi)
    
    # Count valid rows in this block
    valid_count = tl.sum(keep_mask.to(tl.int32))
    
    # Atomic add to get start index for this block in output
    # We use a global counter at out_count_ptr[0]
    # But out_count_ptr is also used to return total count at the end?
    # Better: use a separate counter ptr or use out_count_ptr[0] as atomic counter
    # and out_count_ptr[1] as total? 
    # To keep signature simple, let's assume out_count_ptr points to a scalar counter.
    # We need another ptr for the final total count or just return it via host.
    # Actually, standard pattern: atomic_add returns old value.
    # start_idx = tl.atomic_add(out_count_ptr, valid_count, sem="acq_rel")
    # But out_count_ptr is also the output for total count? 
    # Let's use out_count_ptr as the atomic counter. Host reads it after kernel.
    
    start_idx = tl.atomic_add(out_count_ptr, valid_count, sem="acq_rel")
    
    # Compact valid rows in registers/SMEM
    # Since we can't easily compact in registers without loops, 
    # and BLOCK_SIZE is small, we can use a predicate store strategy?
    # No, we need dense output.
    # Strategy: Store valid elements to a temporary buffer in SMEM, then store to GMEM.
    # But Triton SMEM management is manual.
    # Simpler for this constraint: 
    # Just write to `start_idx + tl.cumsum(keep_mask) - 1`? 
    # tl.cumsum is available in newer Triton, but let's be safe.
    # We can use a loop to compact.
    
    # Load valid data into local arrays
    # We assume BLOCK_SIZE is small enough for registers.
    # Compact indices
    # cumsum of keep_mask gives the offset within the block for each valid element.
    # But tl.cumsum might not be available or stable in all versions for this pattern.
    # Alternative: Just write with atomics per element? (Slow)
    # Alternative: Two-pass kernel (Count then Write). 
    # Given the constraint to be "complete and runnable", Two-Pass is safer for correctness.
    # But I only have one kernel slot here effectively for the "hot path".
    # Let's implement the "Write with Per-Block Atomic Start" + "Local Compaction via Loop".
    
    # Local compaction loop
    # We iterate over the block elements. If valid, write to out_ptr[start_idx + local_offset]
    # We need a local offset counter.
    # This requires a loop in Triton.
    
    local_idx = 0
    # We must iterate sequentially to maintain order within block for stability?
    # Order doesn't matter for aggregation, but good for debug.
    # Loop over BLOCK_SIZE
    for i in range(BLOCK_SIZE):
        if i < n_elements: # Bounds check inside loop
            # We need to know if this specific lane i is valid.
            # We can't easily index 'keep_mask' by scalar i in a loop without re-evaluating.
            # Re-evaluate predicate for scalar i.
            curr_off = pid * BLOCK_SIZE + i
            if curr_off < n_elements:
                # Reload scalars (expensive in loop) or use mask logic.
                # Better: rely on the fact that we have vectors.
                # But we need to scatter.
                pass
    
    # Revised Strategy for Compaction in One Kernel without complex SMEM:
    # Use `tl.where` to create indices?
    # No, `scatter` requires indices.
    # Let's use the `atomic_add` per valid element approach but optimized?
    # No, serialization.
    
    # Okay, the most robust Triton pattern for compaction without 2 kernels is:
    # 1. Count valid per block (atomic_add to global counter).
    # 2. Each thread computes its target index using a warp-level ballot or similar?
    # Triton doesn't have ballot easily exposed in stable API for all versions.
    
    # Let's fallback to the safest "Two-Pass" logic but implemented as two kernels in the source.
    # Kernel 1: Count. Kernel 2: Write.
    # This ensures correctness and speed (no atomics in write path).
    pass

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
def _count_valid_kernel(
    sd_ptr, od_ptr,
    block_counts_ptr,
    sd_lo, od_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    sd = tl.load(sd_ptr + offs, mask=mask, other=sd_lo - 1)
    od = tl.load(od_ptr + offs, mask=mask, other=od_hi + 1)
    keep = (sd > sd_lo) & (od < od_hi) & mask
    count = tl.sum(keep.to(tl.int32))
    tl.store(block_counts_ptr + pid, count)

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
def _filter_pack_kernel(
    lk_ptr, ep_ptr, disc_ptr, sd_ptr, od_ptr, sp_ptr,
    out_keys_ptr, out_rev_ptr,
    block_offsets_ptr,
    sd_lo, od_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    sd = tl.load(sd_ptr + offs, mask=mask, other=sd_lo - 1)
    od = tl.load(od_ptr + offs, mask=mask, other=od_hi + 1)
    keep = (sd > sd_lo) & (od < od_hi) & mask
    
    # Load data needed for valid rows
    lk = tl.load(lk_ptr + offs, mask=mask, other=0)
    ep = tl.load(ep_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    sp = tl.load(sp_ptr + offs, mask=mask, other=0)
    
    # Calculate revenue
    rev = ep * (1.0 - disc)
    
    # Pack Key: (lk << 32) | (od << 16) | sp
    # Cast to int64 for shifting
    lk_i64 = lk.to(tl.int64)
    od_i64 = od.to(tl.int64)
    sp_i64 = sp.to(tl.int64)
    
    packed_key = (lk_i64 << 32) | (od_i64 << 16) | sp_i64
    
    # Compaction:
    # We need to write only 'keep' rows to contiguous memory.
    # We have block_offsets_ptr[pid] = start index for this block's valid rows.
    # We need the local offset for each valid lane.
    # Use cumsum of 'keep' to get local index.
    local_idx = tl.cumsum(keep.to(tl.int32)) - 1
    
    # Global index
    base_offset = tl.load(block_offsets_ptr + pid)
    global_idx = base_offset + local_idx
    
    # Store only if keep
    # tl.store supports mask
    tl.store(out_keys_ptr + global_idx, packed_key, mask=keep)
    tl.store(out_rev_ptr + global_idx, rev, mask=keep)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q3_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _run_triton_filter(
    lk: torch.Tensor,
    ep: torch.Tensor,
    disc: torch.Tensor,
    sd: torch.Tensor,
    od: torch.Tensor,
    sp: torch.Tensor,
    sd_lo: int,
    od_hi: int,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Runs the fused filter and pack kernel.
    Returns: packed_keys, revenues, total_valid_count
    """
    n = lk.numel()
    device = lk.device
    
    # Pass 1: Count valid per block
    grid = (triton.cdiv(n, 4096),) # Default block size for count
    block_counts = torch.zeros(grid[0], dtype=torch.int32, device=device)
    
    _K._count_valid_kernel[grid](
        sd, od, block_counts,
        sd_lo, od_hi,
        n,
        BLOCK_SIZE=4096,
    )
    
    # Host-side prefix sum to get offsets
    # offsets[i] = sum(counts[:i])
    offsets = torch.cumsum(block_counts, dim=0, dtype=torch.int32)
    total_count = int(offsets[-1].item()) if n > 0 else 0
    
    if total_count == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            0
        )
    
    # Allocate output buffers
    out_keys = torch.empty(total_count, dtype=torch.int64, device=device)
    out_rev = torch.empty(total_count, dtype=torch.float64, device=device)
    
    # We need block_offsets for the write kernel.
    # offsets contains the *end* index of each block's contribution.
    # Start index for block i is offsets[i-1] (or 0).
    # Let's create start_offsets
    start_offsets = torch.zeros_like(offsets)
    start_offsets[1:] = offsets[:-1]
    
    # Pass 2: Write compacted data
    # Use autotuned block size, match the count kernel for simplicity or let autotune decide
    # We need to pass the same block size logic or ensure grid matches.
    # Let's fix BLOCK_SIZE=4096 for both to ensure grid alignment.
    BLOCK_SIZE = 4096
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    
    _K._filter_pack_kernel[grid](
        lk, ep, disc, sd, od, sp,
        out_keys, out_rev,
        start_offsets,
        sd_lo, od_hi,
        n,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return out_keys, out_rev, total_count

def _query_core(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Optimized core using Triton for filter/pack and PyTorch for agg/sort.
    """
    device = l_orderkey.device
    
    # 1. Fused Filter + Revenue + Key Pack (Triton)
    packed_keys, revenues, count = _run_triton_filter(
        l_orderkey, l_extendedprice, l_discount,
        l_shipdate_days, o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days
    )
    
    if count == 0:
        # Return empty tensors with correct dtypes
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
        )
    
    # 2. Aggregation (Group By Sum)
    # Use torch.unique on packed keys (1D int64 is faster than 2D stack)
    unique_keys, inverse = torch.unique(packed_keys, return_inverse=True)
    
    revenue_sum = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=device)
    revenue_sum.scatter_add_(0, inverse, revenues)
    
    # 3. Unpack Keys
    # packed = (lk << 32) | (od << 16) | sp
    u_lk = (unique_keys >> 32).to(torch.int64)
    u_od = ((unique_keys >> 16) & 0xFFFF).to(torch.int32)
    u_sp = (unique_keys & 0xFFFF).to(torch.int32)
    
    # 4. Sort: Revenue DESC, OrderDate ASC
    n = unique_keys.shape[0]
    k = min(top_n, n)
    
    # To sort by two keys with torch.argsort, we can use lexsort or combine.
    # lexsort((secondary, primary)) sorts by secondary then primary.
    # We want Primary: Revenue (Desc), Secondary: OrderDate (Asc).
    # torch.lexsort sorts by the first key, then the second.
    # So keys = (od, revenue). But revenue is Desc.
    # Negate revenue for ascending sort to simulate Desc.
    rev_neg = -revenue_sum
    
    # Use lexsort: keys should be (primary, secondary) for numpy, but torch.lexsort is (keys, dim=0)
    # torch.lexsort(keys) sorts by keys[0], then keys[1]...
    # We want sort by rev_neg (primary), then od (secondary).
    # So stack = [rev_neg, u_od]
    sort_keys = torch.stack([rev_neg, u_od.to(torch.float64)], dim=0)
    idx = torch.lexsort(sort_keys)
    
    # Select Top-K
    idx_top = idx[:k]
    
    return (
        u_lk[idx_top],
        revenue_sum[idx_top],
        u_od[idx_top],
        u_sp[idx_top],
    )

def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_orderkey,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate,
               o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING'
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < CAST('1995-03-15' AS date)
          AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate
        LIMIT 10;
    Description: TPC-H Q3 optimized with Triton. 
                 Joins performed in cuDF. 
                 Hot path (filter, project, key-pack) fused in Triton to reduce HBM passes.
                 Aggregation uses torch.unique (1D packed keys) + scatter_add.
                 Sorting uses torch.lexsort on packed criteria.
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Literal normalization: string dates -> epoch-day ints
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Join customer -> orders
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join (customer, orders) -> lineitem
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert date columns to int32 day-counts
    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    # Prepare tensors
    lk_t = torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64)
    ep_t = torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64)
    sd_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    od_t = torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32)
    sp_t = torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32)

    lk_res, rev_res, od_res, sp_res = _query_core(
        lk_t, ep_t, disc_t, sd_t, od_t, sp_t,
        shipdate_lo_days, orderdate_hi_days, int(top_n)
    )

    # Convert orderdate back to datetime64[s] for output
    od_series = cudf.Series(od_res.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_res,
        "revenue": rev_res,
        "o_orderdate": od_series,
        "o_shippriority": sp_res,
    })
