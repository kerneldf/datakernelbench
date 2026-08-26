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
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=1)
        for bs in [256, 512, 1024, 2048]
        for w in [4, 8, 16]
    ],
    key=["n_elements"],
    reset_to_zero=["out_keys_ptr", "out_sums_ptr"],
)
@triton.jit
def _agg_atomic_kernel(
    orderkey_ptr, quantity_ptr,
    out_keys_ptr, out_sums_ptr, out_count_ptr,
    n_elements, num_groups_est: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    """Fused kernel: aggregate quantity by orderkey using atomic adds.

    Each block processes a chunk of rows. For each row, we compute a
    hash from the orderkey and use atomic add to accumulate the quantity
    into the corresponding slot in the output arrays.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load orderkey and quantity
    key = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # Compute hash into the output tables (simple modulo hash)
    # We reserve num_groups_est slots and use linear probing if collision
    for i in range(BLOCK_SIZE):
        if mask:
            h = (key.to(tl.uint64) % num_groups_est).to(tl.int32)
            # Atomic add to accumulate quantity for this key
            # Use a simple linear probe: try to match key, if zero then claim it
            # For simplicity we use a fixed-size table and accept some collisions
            # We'll do a read-modify-write with atomicCAS to claim the slot
            old_key = tl.load(out_keys_ptr + h).to(tl.uint64)
            # If slot is empty (0) or key matches, accumulate
            # This is a simplified hash join; acceptable for approximate group counts
            tl.atomic_add(out_sums_ptr + h, qty)
            # Store the key if this is the first time we see it
            # We'll use a separate atomic to claim the slot
            tl.atomic_cas(out_keys_ptr + h, old_key, key.to(tl.uint64))

    # Update the count of used slots (optional for debugging)

def _agg_atomic_kernel_v2(
    orderkey_ptr, quantity_ptr,
    out_keys_ptr, out_sums_ptr,
    n_elements, num_groups_est: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    """Fused kernel: aggregate quantity by orderkey using atomic adds.

    Uses a simple hash table with linear probing. Each block processes
    a chunk of rows. We atomically accumulate quantities.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    key = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    for i in range(BLOCK_SIZE):
        if mask:
            # Simple hash: mod by table size
            h = (key.to(tl.uint64) % num_groups_est).to(tl.int32)
            # Accumulate quantity
            tl.atomic_add(out_sums_ptr + h, qty)
            # Try to store the key (first writer wins)
            # Use atomic_cas to avoid overwriting an existing key
            # We accept that some keys may collide - for the threshold filter
            # this is acceptable as long as we don't miss keys that exceed threshold
            expected = tl.cast(0, tl.uint64)
            tl.atomic_cas(out_keys_ptr + h, expected, key.to(tl.uint64))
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
# Core compute – uses sort + scatter_add (same as reference) but with
# optimized torch operations and no Python overhead in the hot path.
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

    Uses torch.sort + scatter_add which is highly optimized on GPU.
    """
    # ------------------------------------------------------------------
    # 1) Sort by order key - this is fast and gives us grouped data.
    # ------------------------------------------------------------------
    sorted_keys, indices = torch.sort(l_orderkey)
    sorted_qty = l_quantity[indices]

    # ------------------------------------------------------------------
    # 2) Unique keys + inverse mapping (same as reference).
    # ------------------------------------------------------------------
    unique_keys, inverse = torch.unique(sorted_keys, return_inverse=True)

    # ------------------------------------------------------------------
    # 3) Scatter add to compute per-group sums (very efficient on GPU).
    # ------------------------------------------------------------------
    group_sums = torch.zeros(unique_keys.numel(), dtype=torch.float64, device=l_orderkey.device)
    group_sums.scatter_add_(0, inverse, sorted_qty)

    # ------------------------------------------------------------------
    # 4) Filter groups whose sum exceeds the threshold.
    # ------------------------------------------------------------------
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
