import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ============================================================================
# TRITON KERNEL SOURCE - sort-based group reduction (placeholder for future)
# ============================================================================
# For Q18, the main bottleneck is the group-by aggregation. Using sort-based 
# reduction can be more cache-friendly for large datasets. The kernel below
# is a placeholder demonstrating the pattern, though we use PyTorch sort 
# internally as it's highly optimized.

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 3]
    ],
    key=["n_elements"],
)
@triton.jit
def _filter_threshold_kernel(
    sums_ptr, threshold, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr,
):
    """Minimal filter kernel - just applies threshold comparison."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    sums = tl.load(sums_ptr + offs, mask=mask, other=0.0)
    keep = mask & (sums > threshold)
    
    result = tl.where(keep, 1, 0)
    tl.store(out_ptr + offs, result, mask=mask)
'''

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


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using sort-based reduction.
    This approach avoids the overhead of torch.unique's inverse mapping
    by using sorted grouping which can be more cache-friendly.
    """
    # Sort by orderkey - CUDA sort is highly optimized (Thrust/cuSOLVER)
    sorted_indices = torch.argsort(l_orderkey, stable=True)
    sorted_keys = l_orderkey[sorted_indices]
    sorted_qty = l_quantity[sorted_indices]
    
    # Find group boundaries using comparison (vectorized, no Python loops)
    # Shift by 1 and compare to find transitions
    roll_keys = torch.empty_like(sorted_keys)
    roll_keys[0] = sorted_keys[0] - 1  # Force first element to be "new"
    roll_keys[1:] = sorted_keys[:-1]
    
    # Transition: 1 where key changes, 0 otherwise
    is_new_group = (sorted_keys != roll_keys).view(-1)
    
    # Compute group indices using cumsum
    group_idx = torch.cumsum(is_new_group.view(-1), dim=0)
    num_groups = group_idx[-1].item() + 1
    
    # Compute sums using index-based addition (one pass)
    # This avoids the extra memory allocation of scatter_add with inverse indices
    group_sums = torch.zeros(num_groups, dtype=l_quantity.dtype, device=l_quantity.device)
    group_sums.index_add_(0, group_idx, sorted_qty)
    
    # Extract unique keys (first occurrence of each group)
    new_group_indices = torch.nonzero(is_new_group, as_tuple=True)[0]
    unique_keys = sorted_keys[new_group_indices]
    
    # Use Triton kernel for threshold filter (reduces Python overhead)
    n = num_groups
    valid_mask = torch.zeros(n, dtype=torch.int32, device=unique_keys.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._filter_threshold_kernel[grid](group_sums, float(qty_threshold), valid_mask, n)
    
    # Get indices where sum > threshold
    big_indices = torch.nonzero(valid_mask, as_tuple=True)[0]
    big_keys = unique_keys[big_indices]
    big_sums = group_sums[big_indices]
    
    # Sort unique keys for merge join efficiency
    sorted_order = torch.argsort(unique_keys)
    sorted_unique_keys = unique_keys[sorted_order]
    sorted_sums = group_sums[sorted_order]
    
    return big_keys, big_sums, sorted_unique_keys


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
    
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
    Uses sort-based group reduction which can be more efficient than hash-based
    (unique + scatter_add) for large datasets, combined with Triton filter kernel.
    
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) ---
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
