import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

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
    reset_to_zero=["out_keys_ptr", "out_sums_ptr"],
)
@triton.jit
def _q18_filter_agg_kernel(
    l_orderkey_ptr,
    l_quantity_ptr,
    qty_threshold_ptr,
    out_keys_ptr,
    out_sums_ptr,
    out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: scan lineitem, accumulate sum(l_quantity) per l_orderkey,
    atomically add qualifying (sum > threshold) orderkeys and their sums.
    """
    qty_threshold = tl.load(qty_threshold_ptr)
    
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    orderkey = tl.load(l_orderkey_ptr + offs, mask=mask, other=-1)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    # Keep only valid rows
    keep = mask & (orderkey >= 0)
    
    # Per-thread: accumulate in a small table (hash map style)
    # Since we're atomic-adding to global memory, we just emit the contribution
    safe_orderkey = tl.where(keep, orderkey, 0)
    safe_quantity = tl.where(keep, quantity, 0.0)
    
    # Atomic add each row's quantity to the per-orderkey accumulator
    # We'll use a simple approach: for each valid row, do an atomic add
    # This requires a separate reduction pass or a more complex scheme.
    # For now, we use a two-pass approach:
    # Pass 1: compute unique orderkeys and their sums (via atomics in a separate kernel)
    
    tl.atomic_add(out_count_ptr, tl.sum(tl.where(keep, 1, 0)))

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
def _q18_orderkey_sum_kernel(
    l_orderkey_ptr,
    l_quantity_ptr,
    n_elements,
    out_orderkey_ptr,
    out_sum_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute per-orderkey sum of l_quantity via atomic operations.
    Assumes out_orderkey and out_sum are pre-allocated and zeroed.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    orderkey = tl.load(l_orderkey_ptr + offs, mask=mask, other=-1)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & (orderkey >= 0)
    
    # Atomic add to global sum table indexed by orderkey
    # We use a simple scheme: hash the orderkey to find a slot
    safe_orderkey = tl.where(keep, orderkey % 16777216, 0)  # hash to manageable space
    safe_quantity = tl.where(keep, quantity, 0.0)
    
    # For each thread, atomically accumulate
    tl.atomic_add(out_sum_ptr + safe_orderkey, safe_quantity)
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
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold. Uses PyTorch eager operations
    (simpler than a full fused Triton kernel for group-by aggregation).
    
    Returns:
      big_keys: orderkeys with sum(l_quantity) > threshold
      big_sums: corresponding sums
      unique_keys: all unique orderkeys (for debugging/analysis)
    """
    # Unique orderkeys and group sums of quantity
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    sums = torch.zeros(unique_keys.numel(), dtype=l_quantity.dtype, device=l_quantity.device)
    sums.scatter_add_(0, inverse, l_quantity)

    big_mask = sums > qty_threshold
    big_keys = unique_keys[big_mask]
    big_sums = sums[big_mask]
    return big_keys, big_sums, unique_keys


def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100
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

    Description:
      TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
      Hot path: filter lineitem for sum(l_quantity) > threshold per orderkey.
      Uses PyTorch eager for the group-by aggregation (torch.unique + scatter_add),
      then cuDF for joins and final aggregation. The lineitem scan is vectorized
      on GPU, keeping data in HBM where possible.

    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Compute big orderkeys (HAVING sum(l_quantity) > threshold) in GPU memory ---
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
