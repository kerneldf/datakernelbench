import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd

# Triton kernel source for TPC-H Q18 aggregation (GroupBy Sum + Filter)
# This kernel performs a segmented sum on sorted keys and filters groups based on threshold.
# It fuses the accumulation and filtering steps, writing only qualifying groups to output.
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [256, 512, 1024, 2048]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_groups"],
    reset_to_zero=["out_count_ptr"],
)
@triton.jit
def _q18_agg_kernel(
    keys_ptr,
    vals_ptr,
    starts_ptr,
    counts_ptr,
    threshold,
    out_keys_ptr,
    out_sums_ptr,
    out_count_ptr,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    group_start_idx = pid * GROUPS_PER_BLOCK
    
    # Each block processes a chunk of groups
    for g in range(GROUPS_PER_BLOCK):
        g_idx = group_start_idx + g
        if g_idx >= n_groups:
            break
            
        # Load group metadata
        row_start = tl.load(starts_ptr + g_idx)
        count = tl.load(counts_ptr + g_idx)
        
        # Accumulate sum for this group
        acc = 0.0
        # Loop over rows in the group
        for offset in range(0, count, BLOCK_SIZE):
            offs = offset + tl.arange(0, BLOCK_SIZE)
            mask = offs < count
            # Load values. keys are same for the group, so we just load vals.
            # We assume vals_ptr is sorted corresponding to keys_ptr.
            v = tl.load(vals_ptr + row_start + offs, mask=mask, other=0.0)
            acc += tl.sum(v)
            
        # Filter: check threshold
        if acc > threshold:
            # Atomic increment to get unique output index
            idx = tl.atomic_add(out_count_ptr, 1, 0) # semantic=acquire_release is default
            # Load the key (same for all rows in group, take first)
            key = tl.load(keys_ptr + row_start)
            # Store results
            tl.store(out_keys_ptr + idx, key)
            tl.store(out_sums_ptr + idx, acc)
'''

def _load_kernels():
    """Loads Triton kernels from a temporary file to satisfy JIT requirements."""
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_q18_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q18_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load kernels at module import time
_K = _load_kernels()

def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using a fused Triton kernel on sorted data.
    Returns qualifying order keys, their sums, and all unique keys (for compatibility).
    
    Optimization:
    1. Sorts lineitem by orderkey (coalesced access).
    2. Computes group boundaries (starts/counts).
    3. Triton kernel performs segmented sum + filter in one pass.
    4. Avoids scatter_add random writes and separate filter pass.
    """
    n = l_orderkey.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=l_orderkey.device), \
               torch.empty(0, dtype=torch.float64, device=l_orderkey.device), \
               torch.empty(0, dtype=torch.int64, device=l_orderkey.device)

    # 1. Sort orderkeys and permute quantities
    sorted_keys, sort_indices = torch.sort(l_orderkey)
    sorted_qty = l_quantity[sort_indices]

    # 2. Identify group boundaries (counts per unique key)
    # unique_consecutive requires sorted input
    counts = torch.unique_consecutive(sorted_keys, return_counts=True)[1]
    n_groups = counts.numel()
    
    # 3. Compute start indices for each group
    # starts[i] = sum(counts[:i])
    starts = counts.cumsum(0) - counts
    starts = starts.to(dtype=torch.int64) # Ensure int64 for pointer arithmetic
    counts = counts.to(dtype=torch.int64)

    # 4. Prepare output buffers (max size = n_groups)
    out_keys = torch.empty(n_groups, dtype=torch.int64, device=l_orderkey.device)
    out_sums = torch.empty(n_groups, dtype=torch.float64, device=l_orderkey.device)
    out_count = torch.zeros(1, dtype=torch.int32, device=l_orderkey.device) # Atomic counter

    # 5. Launch Kernel
    # Fixed GROUPS_PER_BLOCK to manage grid size vs atomic contention
    GROUPS_PER_BLOCK = 32
    grid = (triton.cdiv(n_groups, GROUPS_PER_BLOCK),)
    
    _K._q18_agg_kernel[grid](
        sorted_keys,
        sorted_qty,
        starts,
        counts,
        qty_threshold,
        out_keys,
        out_sums,
        out_count,
        n_groups,
        BLOCK_SIZE=1024, # Default, will be autotuned
        GROUPS_PER_BLOCK=GROUPS_PER_BLOCK,
    )

    # 6. Extract valid results
    count = out_count.item()
    valid_keys = out_keys[:count]
    valid_sums = out_sums[:count]
    
    # For compatibility with reference signature (which returned unique_keys as 3rd arg)
    # We return sorted_keys unique values if needed, but reference used it for scatter_add.
    # Here we don't need it downstream, but to match signature:
    unique_keys = sorted_keys[starts] # Reconstruct unique keys from starts
    
    return valid_keys, valid_sums, unique_keys

def run_query(tables: dict[str, cudf.DataFrame], qty_threshold: float = 300.0, limit: int = 100) -> cudf.DataFrame:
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
    
    Description:
      TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
      Hot path (lineitem aggregation) is executed via a fused Triton kernel on sorted tensors.
      Joins and sorting are handled by cuDF for efficiency on string/categorical data.
      
    Params:
      tables (dict[str, cudf.DataFrame]): Input tables ('customer', 'orders', 'lineitem').
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in Triton ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    # Convert torch tensors back to cuDF Series
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    # This filters orders to only those with high quantity lineitems
    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    
    # Join with customer to get c_name
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
    # Note: o_orderdate is datetime64[s], sorting works naturally
    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"], ascending=[False, True]
    ).head(limit)

    # Construct final result with exact column names and order
    result = cudf.DataFrame({
        "c_name": joined["c_name"].reset_index(drop=True),
        "c_custkey": joined["c_custkey"].reset_index(drop=True),
        "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
        "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
        "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
        "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
    })
    return result
