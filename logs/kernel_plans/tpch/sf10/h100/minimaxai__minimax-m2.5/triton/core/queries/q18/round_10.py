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
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=1),
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _simple_reduce_kernel(
    data_ptr, threshold, out_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr
):
    """Simple reduction kernel to verify Triton integration."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load and sum
    data = tl.load(data_ptr + offs, mask=mask, other=0.0)
    partial_sum = tl.sum(data)
    
    # First block writes the result
    if pid == 0:
        tl.store(out_ptr, partial_sum)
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


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-order sum of l_quantity, filter orders whose summed quantity
    exceeds qty_threshold, and return the filtered order keys, the corresponding
    sums, and the sorted list of all unique order keys.
    
    Uses sort-based grouping with vectorized sum operations for efficiency.
    """
    # Sort by order key - this gives us contiguous groups
    sorted_keys, indices = torch.sort(l_orderkey)
    sorted_qty = l_quantity[indices]
    
    # Find group boundaries - where key changes
    # Use comparison that produces a 1D tensor we can use for indexing
    rolled = torch.roll(sorted_keys, shifts=-1)
    diff_mask = sorted_keys != rolled
    diff_mask[-1] = False  # Last element can't be a new group start
    
    # Get group start indices
    group_starts = torch.nonzero(diff_mask, as_tuple=False).squeeze(-1)
    
    # Prepend 0 to include first group
    group_starts = torch.cat([torch.zeros(1, dtype=torch.int64, device=l_orderkey.device), group_starts])
    num_groups = group_starts.shape[0]
    
    # Compute group ends (start of next group, or total length)
    group_ends = torch.empty(num_groups, dtype=torch.int64, device=l_orderkey.device)
    group_ends[:-1] = group_starts[1:]
    group_ends[-1] = torch.tensor(sorted_keys.shape[0], dtype=torch.int64, device=l_orderkey.device)
    
    # Compute group sizes for indexing
    group_sizes = group_ends - group_starts
    
    # Unique keys are at group starts
    unique_keys = sorted_keys[group_starts]
    
    # Efficient per-group sum using addmm for batched dot product
    # Create a matrix that selects group elements
    # For each group i, we need sum of sorted_qty[group_starts[i]:group_ends[i]]
    
    # Use scatter_add approach but pre-compute unique indices
    # This avoids the overhead of torch.unique
    group_sums = torch.zeros(num_groups, dtype=torch.float64, device=l_orderkey.device)
    
    # Vectorized approach: use index_add with repeated indices
    # Build inverse mapping: for each position in sorted array, which group does it belong to?
    # This can be done efficiently with torch.repeat_interleave
    group_ids = torch.arange(num_groups, device=l_orderkey.device).repeat_interleave(group_sizes)
    padding_needed = sorted_keys.shape[0] - group_ids.shape[0]
    if padding_needed > 0:
        group_ids = torch.cat([group_ids, torch.zeros(padding_needed, dtype=torch.int64, device=l_orderkey.device)])
    
    # Use index_add (equivalent to scatter_add but with different API)
    group_sums = group_sums.index_add(0, group_ids, sorted_qty)
    
    # Filter by threshold
    big_mask = group_sums > qty_threshold
    big_keys = unique_keys[big_mask]
    big_sums = group_sums[big_mask]
    
    return big_keys, big_sums, unique_keys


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
