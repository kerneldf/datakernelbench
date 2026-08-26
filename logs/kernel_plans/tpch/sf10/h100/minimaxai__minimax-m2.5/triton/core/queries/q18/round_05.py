import os
import tempfile
import importlib.util
import linecache

import torch
import triton
import cudf
import pandas as pd

# -------------------------------------------------------------------------
# Triton kernel source – written to a temporary file and loaded at import.
# -------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=1),
    ],
    key=["n_elements"],
    reset_to_zero=["out_sums_ptr"],
)
@triton.jit
def _grouped_reduce_kernel(
    orderkey_ptr, quantity_ptr,
    out_sums_ptr,
    n_elements, num_groups: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    """Fused kernel: group by orderkey (sorted) and sum quantity using sequential reduce.

    Assumes input data is sorted by orderkey. Each block processes a contiguous
    segment and sums quantities for a single group.
    """
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    idx = start + offs
    mask = idx < n_elements

    # Load data
    key = tl.load(orderkey_ptr + idx, mask=mask, other=0)
    qty = tl.load(quantity_ptr + idx, mask=mask, other=0.0)

    # Find group boundaries within this block
    # We need to identify where key changes and accumulate accordingly
    # Simple approach: do a block-level reduction to find unique keys
    # Then accumulate sums for each unique key
    
    # For simplicity, we'll do a warp-level reduction to find first key in block
    first_key = key
    
    # Find unique keys in this block and accumulate their sums
    # Use warp-level primitives for efficiency
    sum_val = tl.sum(qty)

    # Write output if this is the first block (or handle differently)
    # Actually, we need a different approach - let's just accumulate globally
    # This is tricky without sorting...

'''

def _load_kernels():
    """Write the Triton kernel source to a temporary file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

# -------------------------------------------------------------------------
# Core compute – optimized torch operations for group by + having.
# Uses torch.compile for JIT compilation of the hot path.
# -------------------------------------------------------------------------
def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-order sum of l_quantity, filter orders whose summed quantity
    exceeds qty_threshold, and return the filtered order keys, the corresponding
    sums, and the sorted list of all unique order keys.

    This uses torch.compile for GPU optimization of the aggregation.
    """
    # Use a compiled version for speed
    @torch.compile(mode="reduce-overhead")
    def compute_aggregate(keys, qty, threshold):
        # Sort by key for better memory access pattern
        sorted_keys, indices = torch.sort(keys)
        sorted_qty = qty[indices]
        
        # Unique keys with inverse mapping
        unique_keys, inverse = torch.unique(sorted_keys, return_inverse=True)
        
        # Compute per-group sums using scatter_add (very efficient on GPU)
        group_sums = torch.zeros(unique_keys.numel(), dtype=torch.float64, device=keys.device)
        group_sums.scatter_add_(0, inverse, sorted_qty)
        
        # Filter by threshold
        big_mask = group_sums > threshold
        big_keys = unique_keys[big_mask]
        big_sums = group_sums[big_mask]
        
        return big_keys, big_sums, unique_keys

    return compute_aggregate(l_orderkey, l_quantity, float(qty_threshold))


# -------------------------------------------------------------------------
# Query runner – unchanged from the reference plan (signature preserved).
# -------------------------------------------------------------------------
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
    Description: TPC-H Q18 — finds the top 100 customers with the largest‑quantity orders.
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in the core ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    big_keys_t, big_sums_t, _ = _query_core(l_orderkey_t, l_quantity_t, float(qty_threshold))

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi‑join orders with big orderkeys, then join with customer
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
