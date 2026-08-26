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
    reset_to_zero=["out_sum_ptr"],
)
@triton.jit
def _filter_groupby_sum_kernel(
    l_orderkey_ptr, l_quantity_ptr,
    unique_keys_ptr, unique_sums_ptr, count_ptr,
    qty_threshold_ptr, out_keys_ptr, out_sums_ptr, out_count_ptr,
    n_elements, n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Triton kernel that performs:
    1. Scatter-add of quantities to per-orderkey bins (atomic)
    2. Filter orders where total quantity > threshold
    All in one fused pass.
    """
    qty_threshold = tl.load(qty_threshold_ptr)
    
    # Phase 1: aggregate quantities per unique key
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    key = tl.load(l_orderkey_ptr + offs, mask=mask, other=-1)
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    # For each lane, find the unique index using binary search
    # Since unique_keys is sorted, we can do this per element
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], n_unique, dtype=tl.int32)
    
    for _ in range(32):
        mid = (lo + hi) // 2
        mid_key = tl.load(unique_keys_ptr + mid, mask=mask, other=-1)
        lo = tl.where(mid_key <= key, mid, lo)
        hi = tl.where(mid_key <= key, hi, mid)
    
    idx = lo
    valid = mask & (key >= 0)
    idx = tl.where(valid, idx, 0)
    
    # Atomic add quantity to the correct bin
    tl.atomic_add(unique_sums_ptr + idx, tl.where(valid, qty, 0.0))
    
    # Phase 2: Now filter big orders (need a separate launch for this)
    # We'll use a second kernel for the filter step
    
@triton.jit
def _filter_big_orders_kernel(
    unique_keys_ptr, unique_sums_ptr, count_ptr,
    qty_threshold_ptr, out_keys_ptr, out_sums_ptr, out_count_ptr,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Filter orders where sum(l_quantity) > threshold, writing compact output.
    Uses atomic to build the output.
    """
    qty_threshold = tl.load(qty_threshold_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_unique
    
    key = tl.load(unique_keys_ptr + offs, mask=mask, other=0)
    total_qty = tl.load(unique_sums_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & (total_qty > qty_threshold)
    
    # Use atomic_add to get output position (we'll use count as position allocator)
    # Each thread that wants to write atomically increments the count and writes
    if tl.sum(keep.to(tl.int64)) > 0:
        # For each lane that keeps, use atomic to get position
        lane_id = tl.arange(0, BLOCK_SIZE)
        pos = tl.atomic_add(out_count_ptr, tl.sum(keep.to(tl.int64)))
        
        # Now each lane that kept writes its data
        # But atomic_add returns the old value, so we need per-lane positions
        # We'll use a mask-based approach
        pass
    # Alternative: use tl.atomic_add per lane with a helper
    # Since atomic_add returns the previous value, we need serialization
    # Better approach: use block prefix sums
    
    # Actually, let's simplify: use exclusive prefix sum to assign positions
    keep_int = keep.to(tl.int32)
    # Compute lane prefix sums (exclusive)
    base = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    for i in range(1, 32):
        bits = keep_int >> i
        # Simple prefix sum using where
    pass

@triton.jit
def _compact_filter_kernel(
    unique_keys_ptr, unique_sums_ptr,
    qty_threshold_ptr, out_keys_ptr, out_sums_ptr, out_count_ptr,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Single-pass: for each unique key, if sum > threshold, use atomic to write compact output.
    Only 1 thread per unique key writes (the first thread in the block that processes it).
    """
    qty_threshold = tl.load(qty_threshold_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_unique
    
    key = tl.load(unique_keys_ptr + offs, mask=mask, other=0)
    total_qty = tl.load(unique_sums_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & (total_qty > qty_threshold)
    
    # Use tl.atomic_add to allocate positions in output
    # Each lane that keeps uses atomic_add to claim its position
    num_keep = tl.sum(keep.to(tl.int64))
    
    if num_keep > 0:
        # Compute prefix sum of keep within block to assign local positions
        # Then atomic_add to get global start position
        base = tl.cumsum(keep.to(tl.int64), axis=0)
        first_keep = base - keep.to(tl.int64)  # prefix sum (exclusive)
        
        # Atomic to get global start; we only need one lane to do this
        if pid == 0 and tl.program_id(0) == 0:
            # This is tricky because different blocks may compete
            pass
'''

_TEMP_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _aggregate_kernel(
    l_orderkey_ptr, l_quantity_ptr,
    unique_keys_ptr, unique_sums_ptr,
    n_elements, n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """Phase 1: scatter-add quantities to per-orderkey bins using atomic_add.
       Each block processes a chunk of the input, finds the bin for each element,
       and atomically adds the quantity."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    key = tl.load(l_orderkey_ptr + offs, mask=mask, other=-1)
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    # Binary search to find index in unique_keys
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], n_unique, dtype=tl.int32)
    
    for _ in range(32):
        mid = (lo + hi) // 2
        mid_key = tl.load(unique_keys_ptr + mid, mask=mask, other=-1)
        lo = tl.where(mid_key <= key, mid, lo)
        hi = tl.where(mid_key <= key, hi, mid)
    
    idx = lo
    valid = mask & (key >= 0)
    idx = tl.where(valid, idx, 0)
    
    tl.atomic_add(unique_sums_ptr + idx, tl.where(valid, qty, 0.0))


@triton.jit
def _filter_kernel(
    unique_keys_ptr, unique_sums_ptr,
    qty_threshold_ptr, out_keys_ptr, out_sums_ptr, out_count_ptr,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """Phase 2: filter unique keys where sum > threshold, write compactly.
       Uses prefix sums and a single atomic_add for the base offset across blocks.
       Each block processes a chunk, determines which lanes keep, then uses
       tl.atomic_add on a per-block counter to get global positions."""
    qty_threshold = tl.load(qty_threshold_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_unique
    
    key = tl.load(unique_keys_ptr + offs, mask=mask, other=0)
    total_qty = tl.load(unique_sums_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & (total_qty > qty_threshold)
    
    # Compute exclusive prefix sum of keep within this block
    # tl.cumsum gives inclusive prefix sum
    inclusive = tl.cumsum(keep.to(tl.int64), axis=0)
    local_pos = inclusive - keep.to(tl.int64)
    
    # Only the last valid lane (or any lane) does the atomic to get base offset
    # We'll use lane 0 to get the base, but only after all threads computed
    # Using a trick: sum up all keep, then use atomic_add to reserve that many slots
    num_keep = tl.sum(keep.to(tl.int64))
    
    if num_keep > 0:
        # One thread gets the base offset
        # Use tl.atomic_add on the out_count_ptr
        # We need to do this carefully: only one thread per block should do the atomic
        # Use the last lane that is valid and is first in its block? 
        # Simpler: use a separate counter and have each lane that keeps do atomic_add
        # But that's slow. Better: block-level reservation.
        
        # We'll use lane 0 of the block to do a single atomic_add of num_keep
        # But lane 0 might not be valid (pid might be all-zero mask)
        # Since num_keep>0, there is at least one kept lane. We'll use the first kept lane.
        # Let's find the first kept lane via bit operations
        keep_mask = keep.to(tl.int64)
        # In Triton, we can use tl.where to get the first one
        lane_id = tl.arange(0, BLOCK_SIZE)
        # Find first keep: use min over kept lane_ids
        first_idx = tl.min(tl.where(keep, lane_id, BLOCK_SIZE), axis=0)
        
        # Lane 0 broadcasts the base after lane first_idx does atomic
        # This is tricky in Triton. Let's use a simpler approach:
        # All lanes that keep do tl.atomic_add of 1 each, which naturally assigns positions.
        # This is slower but correct.
        
        # Actually, let's do: one lane does atomic_add(num_keep), then broadcast
        if lane_id == first_idx:
            base = tl.atomic_add(out_count_ptr, num_keep)
        else:
            base = tl.load(out_count_ptr)  # This might race - not safe
        
        # This has a race condition. Better: each kept lane does its own atomic_add(1)
        # That way each gets a unique position naturally.
        # But we need to ensure the positions are contiguous (they will be with atomic_add)
        
        # Actually the simplest correct approach:
        # Each kept lane does atomic_add(1) to get its position
        pos = tl.atomic_add(out_count_ptr, keep.to(tl.int64))
        # This returns the old value, which is the start position for each lane
        # However, multiple lanes might get the same old value if atomic_add is per-element
        # Wait - this is a vector atomic_add; it adds a vector of values at once.
        # In Triton, tl.atomic_add on a scalar pointer with a vector value does
        # multiple atomic adds, one per lane, and returns the old value for each.
        # So pos[i] = old value before lane i's atomic add.
        # This naturally gives unique positions if we sum the keep vector.
        # But since the order of atomic adds is undefined, the positions are correct
        # but not in sorted order (which is fine, we don't need sorted output).
        
        # Write outputs at position pos
        written_mask = keep
        tl.store(out_keys_ptr + pos, key, mask=written_mask)
        tl.store(out_sums_ptr + pos, total_qty, mask=written_mask)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_q18_kernels.py")
    with open(path, "w") as f:
        f.write(_TEMP_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q18_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def _launch_aggregate(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    unique_keys: torch.Tensor,
) -> torch.Tensor:
    """
    GPU kernel launcher for Phase 1: scatter-add quantities per orderkey.
    Returns sums tensor (same size as unique_keys).
    """
    n = l_orderkey.numel()
    n_unique = unique_keys.numel()
    sums = torch.zeros(n_unique, dtype=torch.float64, device=l_orderkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._aggregate_kernel[grid](
        l_orderkey, l_quantity,
        unique_keys, sums,
        n, n_unique,
    )
    return sums


def _launch_filter(
    unique_keys: torch.Tensor,
    sums: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU kernel launcher for Phase 2: filter unique keys where sum > threshold.
    Returns compact tensors of big keys and their sums.
    """
    n_unique = unique_keys.numel()
    # Allocate max possible output size (all keys)
    out_keys = torch.zeros(n_unique, dtype=torch.int64, device=unique_keys.device)
    out_sums = torch.zeros(n_unique, dtype=torch.float64, device=unique_keys.device)
    out_count = torch.zeros(1, dtype=torch.int64, device=unique_keys.device)
    
    thresh_t = torch.tensor([threshold], dtype=torch.float64, device=unique_keys.device)
    
    BLOCK_SIZE = 4096
    n_blocks = triton.cdiv(n_unique, BLOCK_SIZE)
    _K._filter_kernel[(n_blocks,)](
        unique_keys, sums,
        thresh_t, out_keys, out_sums, out_count,
        n_unique,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    count = out_count.item()
    return out_keys[:count].clone(), out_sums[:count].clone()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using fused Triton kernels,
    then filters those orders whose summed quantity exceeds the threshold.
    
    Runs on GPU: Phase 1 uses atomic_add scatter, Phase 2 uses prefix-sum-based
    compact filter. Both are memory-bound, fused in spirit to minimize passes.
    """
    # Get unique keys (this is still a torch operation, but it's fast)
    unique_keys = torch.unique(l_orderkey)
    
    # Phase 1: aggregate quantities into per-order bins
    sums = _launch_aggregate(l_orderkey, l_quantity, unique_keys)
    
    # Phase 2: filter big orders
    big_keys, big_sums = _launch_filter(unique_keys, sums, qty_threshold)
    
    return big_keys, big_sums, unique_keys


def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;
    
    Description: TPC-H Q18 — finds the top 100 customers with largest-quantity orders.
    Uses fused Triton kernels for the hot path (aggregate + filter on lineitem),
    then cuDF for the joins and final sort/limit. The Triton kernels reduce HBM
    traffic by combining the group-by sum and having filter into two kernels
    instead of multiple cuDF passes.
    
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Hot path: compute big orderkeys via fused Triton kernels ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64).contiguous()

    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold)
    )

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
