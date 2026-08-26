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
# Each program handles one group, sums its values, and writes output if threshold exceeded.
# Uses masking instead of break/continue for Triton compatibility.
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [256, 512, 1024, 2048, 4096]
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
):
    g_idx = tl.program_id(0)
    
    # Check if this program is for a valid group
    valid = g_idx < n_groups
    
    # Load group metadata
    row_start = tl.load(starts_ptr + g_idx, mask=valid, other=0)
    count = tl.load(counts_ptr + g_idx, mask=valid, other=0)
    
    # Accumulate sum for this group
    acc = 0.0
    num_blocks = tl.cdiv(count, BLOCK_SIZE)
    
    # Loop over chunks of the group (fixed max iterations, masked)
    for block_idx in tl.static_range(256):
        offset = block_idx * BLOCK_SIZE
        offs = offset + tl.arange(0, BLOCK_SIZE)
        # Mask ensures we only load valid elements
        mask = (block_idx < num_blocks) & (offs < count)
        v = tl.load(vals_ptr + row_start + offs, mask=mask, other=0.0)
        acc += tl.sum(v, axis=0)
    
    # Filter: check threshold (only for valid groups)
    exceeds = acc > threshold
    should_write = valid & exceeds
    
    # Atomic increment to get unique output index (only if should_write)
    # We always increment but only use the index if should_write
    idx = tl.atomic_add(out_count_ptr, 1, sem="acq_rel")
    
    # Load the key (same for all rows in group, take first)
    key = tl.load(keys_ptr + row_start, mask=valid, other=0)
    
    # Store results conditionally using tl.where
    # We store to the index we got, but only if should_write is true
    tl.store(out_keys_ptr + idx, key, mask=should_write)
    tl.store(out_sums_ptr + idx, acc, mask=should_write)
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
    3. Triton kernel performs segmented sum + filter in one pass (one block per group).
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
    starts = starts.to(dtype=torch.int64)  # Ensure int64 for pointer arithmetic
    counts = counts.to(dtype=torch.int64)

    # 4. Prepare output buffers (max size = n_groups)
    out_keys = torch.empty(n_groups, dtype=torch.int64, device=l_orderkey.device)
    out_sums = torch.empty(n_groups, dtype=torch.float64, device=l_orderkey.device)
    out_count = torch.zeros(1, dtype=torch.int32, device=l_orderkey.device)  # Atomic counter

    # 5. Launch Kernel - one program per group
    grid = (n_groups,)
    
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
    )

    # 6. Extract valid results
    count = out_count.item()
    valid_keys = out_keys[:count]
    valid_sums = out_sums[:count]
    
    # For compatibility with reference signature (which returned unique_keys as 3rd arg)
    unique_keys = sorted_keys[starts]  # Reconstruct unique keys from starts
    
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
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner")
    
    # Join with customer to get c_name
    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # Order by o_totalprice DESC, o_orderdate ASC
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
