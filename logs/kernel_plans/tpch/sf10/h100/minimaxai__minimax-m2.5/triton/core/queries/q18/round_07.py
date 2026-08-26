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
    reset_to_zero=["out_sums_ptr", "out_keys_ptr"],
)
@triton.jit
def _hash_agg_kernel(
    orderkey_ptr, quantity_ptr,
    out_keys_ptr, out_sums_ptr,
    n_elements, num_buckets: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    """Hash-based group by aggregation using atomic operations.
    
    Each block processes a chunk of rows. Uses a hash table with linear probing
    to accumulate quantities per unique orderkey.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load data
    key = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # Process each element in the block
    for i in range(BLOCK_SIZE):
        if mask:
            # Compute hash - use lower bits
            h = (key & (num_buckets - 1)).to(tl.int32)
            
            # Linear probe - try up to 8 times
            for probe in range(8):
                idx = (h + probe) % num_buckets
                
                # Try to claim the slot
                old = tl.load(out_keys_ptr + idx).to(tl.uint64)
                zero = tl.cast(0, tl.uint64)
                
                # Use CAS to claim the slot atomically
                claimed = tl.atomic_cas(out_keys_ptr + idx, zero, key.to(tl.uint64))
                
                # If we claimed it (was zero), add our quantity
                if claimed == zero:
                    tl.atomic_add(out_sums_ptr + idx, qty)
                    break
                # If key matches, just add
                elif claimed == key.to(tl.uint64):
                    tl.atomic_add(out_sums_ptr + idx, qty)
                    break

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=1),
    ],
    key=["n_elements"],
)
@triton.jit
def _copy_kernel(src_ptr, dst_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Simple copy kernel for moving data."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    val = tl.load(src_ptr + offs, mask=mask, other=0)
    tl.store(dst_ptr + offs, val, mask=mask)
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
    """
    n = l_orderkey.numel()
    
    # Size the hash table - power of 2 >= estimated unique keys
    # Use 2x the expected unique count to reduce collisions
    est_unique = min(n // 10 + 1, 10_000_000)  # Estimate ~10 items per orderkey
    num_buckets = 1 << ((est_unique * 2 - 1).bit_length())
    num_buckets = max(num_buckets, 1024)
    num_buckets = min(num_buckets, 2**18)  # Cap at 256K buckets
    
    # Allocate hash table
    out_keys = torch.zeros(num_buckets, dtype=torch.uint64, device=l_orderkey.device)
    out_sums = torch.zeros(num_buckets, dtype=torch.float64, device=l_orderkey.device)
    
    # Launch hash aggregation kernel - BLOCK_SIZE is provided by autotune config
    grid = (triton.cdiv(n, 1024),)  # Use 1024 as base, autotune will override
    
    _K._hash_agg_kernel[grid](
        l_orderkey, l_quantity,
        out_keys, out_sums,
        n, num_buckets
    )
    
    # Extract valid entries (non-zero keys)
    valid_mask = out_keys != 0
    big_keys = out_keys[valid_mask].to(torch.int64)
    big_sums = out_sums[valid_mask]
    
    # Filter by threshold
    big_mask = big_sums > qty_threshold
    big_keys = big_keys[big_mask]
    big_sums = big_sums[big_mask]
    
    # For third return, we need sorted unique keys
    # Sort the big keys
    unique_keys = torch.sort(big_keys).values if big_keys.numel() > 0 else big_keys
    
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
