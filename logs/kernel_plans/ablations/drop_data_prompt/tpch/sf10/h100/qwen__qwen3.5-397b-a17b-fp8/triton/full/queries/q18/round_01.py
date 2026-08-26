import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd

# =============================================================================
# Triton Kernel Source
# =============================================================================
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
    reset_to_zero=["sums_ptr", "counters_ptr", "out_counter_ptr"],
)
@triton.jit
def _q18_kernel(
    inverse_ptr,
    quantity_ptr,
    counts_ptr,
    sums_ptr,
    counters_ptr,
    unique_keys_ptr,
    out_keys_ptr,
    out_sums_ptr,
    out_counter_ptr,
    threshold,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load group ID and quantity
    group_id = tl.load(inverse_ptr + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    
    # Accumulate sum for the group
    tl.atomic_add(sums_ptr + group_id, qty, mask=mask)
    
    # Increment completion counter for the group
    # atomic_add returns old value, so +1 gives the new count
    old_cnt = tl.atomic_add(counters_ptr + group_id, 1, mask=mask)
    new_cnt = old_cnt + 1
    
    # Load total count for this group
    total_cnt = tl.load(counts_ptr + group_id, mask=mask)
    
    # Check if this is the last row for the group
    is_last = (new_cnt == total_cnt)
    
    # Only proceed if this is the last row and within bounds
    keep = mask & is_last
    
    # Load the computed sum
    s = tl.load(sums_ptr + group_id, mask=keep)
    
    # Check threshold
    passed = s > threshold
    
    # Final mask for output
    final_keep = keep & passed
    
    # Get output index (atomic increment)
    # Only active lanes increment and get a unique index
    idx = tl.atomic_add(out_counter_ptr, 1, mask=final_keep)
    
    # Load unique key
    key = tl.load(unique_keys_ptr + group_id, mask=final_keep)
    
    # Store results
    tl.store(out_keys_ptr + idx, key, mask=final_keep)
    tl.store(out_sums_ptr + idx, s, mask=final_keep)
'''

# =============================================================================
# Kernel Loader
# =============================================================================
def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_q18_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q18_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

# =============================================================================
# Query Core (Triton Optimized)
# =============================================================================
def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using Triton, filtering orders 
    whose summed quantity exceeds the threshold. Fuses aggregation, 
    completion check, filtering, and output gathering into one kernel.
    
    Returns:
        big_keys: Orderkeys with sum(qty) > threshold.
        big_sums: Their corresponding sums.
        unique_keys: All unique orderkeys (for signature compatibility).
    """
    # Get unique keys and mapping (inverse) + counts
    # torch.unique is efficient prep; Triton handles the heavy accumulation/filter
    unique_keys, inverse, counts = torch.unique(
        l_orderkey, return_inverse=True, return_counts=True
    )
    n_unique = unique_keys.numel()
    n_elements = l_orderkey.numel()
    
    # Allocate buffers
    sums = torch.zeros(n_unique, dtype=torch.float64, device=l_orderkey.device)
    counters = torch.zeros(n_unique, dtype=torch.int64, device=l_orderkey.device)
    out_keys = torch.zeros(n_unique, dtype=torch.int64, device=l_orderkey.device)
    out_sums = torch.zeros(n_unique, dtype=torch.float64, device=l_orderkey.device)
    out_counter = torch.zeros(1, dtype=torch.int64, device=l_orderkey.device)
    
    # Launch Triton kernel
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q18_kernel[grid](
        inverse,
        l_quantity,
        counts,
        sums,
        counters,
        unique_keys,
        out_keys,
        out_sums,
        out_counter,
        float(qty_threshold),
        n_elements,
    )
    
    # Retrieve actual output size
    n_out = out_counter.item()
    
    # Slice outputs
    big_keys = out_keys[:n_out]
    big_sums = out_sums[:n_out]
    
    return big_keys, big_sums, unique_keys

# =============================================================================
# Run Query
# =============================================================================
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
      Hot path (lineitem aggregation) is fused in Triton: 
      1. torch.unique provides group mapping (inverse) and counts.
      2. Triton kernel accumulates sums, checks completion per group, 
         filters by threshold, and writes qualifying results in one pass.
      This reduces memory traffic compared to separate scatter_add + filter + gather.
      Joins and sorting remain in cuDF for robustness.
    Params:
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
