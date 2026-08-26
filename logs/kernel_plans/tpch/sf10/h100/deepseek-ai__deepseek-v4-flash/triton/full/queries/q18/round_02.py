import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _aggregate_kernel(
    l_orderkey_ptr, l_quantity_ptr,
    unique_keys_ptr, unique_sums_ptr,
    n_elements, n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """Phase 1: scatter-add quantities to per-orderkey bins using atomic_add."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    key = tl.load(l_orderkey_ptr + offs, mask=mask, other=-1)
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    # Binary search to find index in unique_keys
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], n_unique, dtype=tl.int32)
    
    for _ in range(32):
        mid = (lo + hi) // 2
        mid_key = tl.load(unique_keys_ptr + mid, mask=mask, other=-1)
        lo = tl.where(mid_key <= key, mid, lo)
        hi = tl.where(mid_key <= key, hi, mid)
    
    idx = lo
    valid = mask & (key >= 0)
    idx = tl.where(valid, idx, 0)
    
    tl.atomic_add(unique_sums_ptr + idx, tl.where(valid, qty, 0.0))


@triton.jit
def _filter_kernel(
    unique_keys_ptr, unique_sums_ptr,
    qty_threshold_ptr, out_keys_ptr, out_sums_ptr, out_count_ptr,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """Phase 2: filter unique keys where sum > threshold, write compactly."""
    qty_threshold = tl.load(qty_threshold_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_unique
    
    key = tl.load(unique_keys_ptr + offs, mask=mask, other=0)
    total_qty = tl.load(unique_sums_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & (total_qty > qty_threshold)
    
    # Each kept lane does atomic_add(1) to claim a unique position
    pos = tl.atomic_add(out_count_ptr, keep.to(tl.int64))
    
    # Write outputs at claimed positions
    tl.store(out_keys_ptr + pos, key, mask=keep)
    tl.store(out_sums_ptr + pos, total_qty, mask=keep)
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


def _launch_aggregate(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    unique_keys: torch.Tensor,
) -> torch.Tensor:
    """
    GPU kernel launcher for Phase 1: scatter-add quantities per orderkey.
    Returns sums tensor (same size as unique_keys).
    """
    n = l_orderkey.numel()
    n_unique = unique_keys.numel()
    sums = torch.zeros(n_unique, dtype=torch.float64, device=l_orderkey.device)
    
    BLOCK_SIZE = 4096
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._aggregate_kernel[grid](
        l_orderkey, l_quantity,
        unique_keys, sums,
        n, n_unique,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return sums


def _launch_filter(
    unique_keys: torch.Tensor,
    sums: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU kernel launcher for Phase 2: filter unique keys where sum > threshold.
    Returns compact tensors of big keys and their sums.
    """
    n_unique = unique_keys.numel()
    # Allocate max possible output size (all keys)
    out_keys = torch.zeros(n_unique, dtype=torch.int64, device=unique_keys.device)
    out_sums = torch.zeros(n_unique, dtype=torch.float64, device=unique_keys.device)
    out_count = torch.zeros(1, dtype=torch.int64, device=unique_keys.device)
    
    thresh_t = torch.tensor([threshold], dtype=torch.float64, device=unique_keys.device)
    
    BLOCK_SIZE = 4096
    n_blocks = triton.cdiv(n_unique, BLOCK_SIZE)
    _K._filter_kernel[(n_blocks,)](
        unique_keys, sums,
        thresh_t, out_keys, out_sums, out_count,
        n_unique,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    count = out_count.item()
    return out_keys[:count].clone(), out_sums[:count].clone()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity using fused Triton kernels,
    then filters those orders whose summed quantity exceeds the threshold.
    
    Runs on GPU: Phase 1 uses atomic_add scatter, Phase 2 uses atomic-add-based
    compact filter. Both are memory-bound, designed to minimize HBM traffic.
    """
    # Get unique keys (torch operation, fast for sorted data)
    unique_keys = torch.unique(l_orderkey)
    
    # Phase 1: aggregate quantities into per-order bins
    sums = _launch_aggregate(l_orderkey, l_quantity, unique_keys)
    
    # Phase 2: filter big orders
    big_keys, big_sums = _launch_filter(unique_keys, sums, qty_threshold)
    
    return big_keys, big_sums, unique_keys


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
    
    Description: TPC-H Q18 — finds the top 100 customers with largest-quantity orders.
    Uses fused Triton kernels for the hot path (aggregate + filter on lineitem),
    then cuDF for the joins and final sort/limit. The Triton kernels reduce HBM
    traffic by combining the group-by sum and having filter into two kernels
    instead of multiple cuDF passes.
    
    Params:
      qty_threshold (float): HAVING sum(l_quantity) > threshold.
      limit (int): number of rows to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # --- Hot path: compute big orderkeys via fused Triton kernels ---
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64).contiguous()

    big_keys_t, big_sums_t, _ = _query_core(
        l_orderkey_t, l_quantity_t, float(qty_threshold)
    )

    # Build a cuDF DataFrame of qualifying orderkeys + their total quantity
    df_big = cudf.DataFrame({
        "o_orderkey": cudf.Series(big_keys_t),
        "sum_qty": cudf.Series(big_sums_t),
    })

    # Semi-join orders with big orderkeys, then join with customer
    orders_filtered = df_orders.merge(
        df_big, left_on="o_orderkey", right_on="o_orderkey", how="inner"
    )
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
