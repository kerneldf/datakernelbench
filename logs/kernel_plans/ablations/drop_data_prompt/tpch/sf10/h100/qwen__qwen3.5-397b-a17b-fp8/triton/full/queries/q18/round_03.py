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
# Triton Kernel Source - Fused filter + compact for threshold results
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
    key=["n_groups"],
    reset_to_zero=["out_keys_ptr", "out_sums_ptr", "out_counter_ptr"],
)
@triton.jit
def _q18_filter_compact_kernel(
    unique_keys_ptr,
    sums_ptr,
    out_keys_ptr,
    out_sums_ptr,
    out_counter_ptr,
    threshold,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Filter groups by threshold and compact output.
    Each block processes BLOCK_SIZE groups, writes qualifying results.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_groups
    
    # Load keys and sums
    keys = tl.load(unique_keys_ptr + offs, mask=mask, other=0)
    sums = tl.load(sums_ptr + offs, mask=mask, other=0.0)
    
    # Filter by threshold
    passed = sums > threshold
    keep = mask & passed
    
    # Count how many in this block pass
    n_pass = tl.sum(keep.to(tl.int32))
    
    # Get starting output index for this block
    block_start = tl.atomic_add(out_counter_ptr, n_pass, mask=pid == 0)
    
    # Compute write positions using exclusive scan
    # For each passing element, compute its offset within passing elements
    cumsum = tl.cumsum(keep.to(tl.int32))
    write_idx = block_start + cumsum - 1
    
    # Store results at computed positions
    tl.store(out_keys_ptr + write_idx, keys, mask=keep)
    tl.store(out_sums_ptr + write_idx, sums, mask=keep)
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
# Query Core - Use torch for grouping, Triton for filter+compact
# =============================================================================
def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters orders 
    whose summed quantity exceeds the threshold.
    
    Strategy:
    1. torch.unique for grouping (efficient on GPU)
    2. torch.scatter_add_ for sum aggregation (highly optimized)
    3. Triton kernel for threshold filter + output compaction (fused)
    
    Returns:
        big_keys: Orderkeys with sum(qty) > threshold.
        big_sums: Their corresponding sums.
        unique_keys: All unique orderkeys (for signature compatibility).
    """
    # Step 1: Get unique orderkeys and group mapping
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    n_groups = unique_keys.numel()
    
    # Step 2: Aggregate quantities per group using scatter_add (optimized)
    sums = torch.zeros(n_groups, dtype=torch.float64, device=l_orderkey.device)
    sums.scatter_add_(0, inverse, l_quantity)
    
    # Step 3: Triton kernel for filter + compact (fused operation)
    out_keys = torch.zeros(n_groups, dtype=torch.int64, device=l_orderkey.device)
    out_sums = torch.zeros(n_groups, dtype=torch.float64, device=l_orderkey.device)
    out_counter = torch.zeros(1, dtype=torch.int64, device=l_orderkey.device)
    
    grid = lambda meta: (triton.cdiv(n_groups, meta["BLOCK_SIZE"]),)
    _K._q18_filter_compact_kernel[grid](
        unique_keys,
        sums,
        out_keys,
        out_sums,
        out_counter,
        float(qty_threshold),
        n_groups,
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
      Hot path optimization:
      1. torch.unique + scatter_add_ for efficient groupby aggregation
      2. Triton fused kernel for threshold filter + output compaction
      This reduces memory passes compared to separate filter + non-zero extraction.
      Joins and sorting remain in cuDF for robustness with string columns.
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
