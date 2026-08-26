import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Strategy for Q18 hot path:
#
# The reference uses torch.unique (GPU radix sort, O(N log N) on 60M rows)
# + scatter_add. Both are slow.
#
# Faster approach: use cuDF groupby (hash-based, O(N)) to compute
# per-orderkey sum(l_quantity), convert result to tensors, then apply
# the threshold filter with a Triton kernel.
#
# cuDF groupby is significantly faster than torch.unique (sort-based) for
# this cardinality (~1.5M unique keys out of 60M rows).
#
# The Triton kernel handles the threshold filter pass over the ~1.5M
# group sums — fused load+compare+store in one pass.
# ---------------------------------------------------------------------------

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q18_threshold_kernel(
    keys_ptr,        # int64: unique orderkeys (n_groups)
    sums_ptr,        # float64: per-group sums (n_groups)
    out_keys_ptr,    # int64 output: keys passing threshold
    out_sums_ptr,    # float64 output: sums passing threshold
    count_ptr,       # int64 output: number passing (scalar)
    threshold,       # float64 scalar: qty threshold
    n_groups,        # int: number of groups
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused threshold filter over group sums.
    One HBM pass over ~1.5M (key, sum) pairs.
    Uses cumsum for compact write — no atomics on output indices.
    Uses single atomic_add only for the block base offset.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_groups

    keys = tl.load(keys_ptr + offs, mask=mask, other=0)
    sums = tl.load(sums_ptr + offs, mask=mask, other=0.0)

    keep = mask & (sums > threshold)
    n_keep = tl.sum(keep.to(tl.int32))

    if n_keep > 0:
        base = tl.atomic_add(count_ptr, n_keep)
        keep_i32 = keep.to(tl.int32)
        # inclusive cumsum within block
        cumsum = tl.cumsum(keep_i32, axis=0)
        # exclusive offset for each passing lane
        local_off = cumsum - 1
        out_idx = base + local_off
        tl.store(out_keys_ptr + out_idx, keys, mask=keep)
        tl.store(out_sums_ptr + out_idx, sums, mask=keep)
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


def _warmup_kernels() -> None:
    """Pre-compile Triton kernel at module load time to avoid JIT on first query."""
    try:
        device = torch.device("cuda", 0)
        n = 1024
        keys = torch.arange(n, dtype=torch.int64, device=device)
        sums = torch.ones(n, dtype=torch.float64, device=device) * 400.0
        out_keys = torch.empty(n, dtype=torch.int64, device=device)
        out_sums = torch.empty(n, dtype=torch.float64, device=device)
        count = torch.zeros(1, dtype=torch.int64, device=device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _K._q18_threshold_kernel[grid](
            keys, sums, out_keys, out_sums, count,
            300.0, n,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
        torch.cuda.synchronize()
    except Exception:
        pass


_warmup_kernels()


def _launch_threshold(
    keys_t: torch.Tensor,
    sums_t: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Triton fused threshold filter over group (key, sum) pairs.
    One coalesced HBM pass over ~1.5M pairs (~24 MB).
    Returns (big_keys, big_sums).
    """
    n_groups = keys_t.numel()
    device = keys_t.device
    # Allocate worst-case output (in practice <<1% of groups pass for threshold=300)
    out_keys = torch.empty(n_groups, dtype=torch.int64, device=device)
    out_sums = torch.empty(n_groups, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.int64, device=device)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_groups, BLOCK_SIZE),)
    _K._q18_threshold_kernel[grid](
        keys_t,
        sums_t,
        out_keys,
        out_sums,
        count,
        float(qty_threshold),
        n_groups,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )
    n_big = int(count.item())
    return out_keys[:n_big].clone(), out_sums[:n_big].clone()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold.

    Hot path:
      1. cuDF groupby (hash-based, O(N)) on the cupy-backed tensors —
         much faster than torch.unique (sort-based, O(N log N)) for 60M rows
         with ~1.5M unique keys. Converts back to tensors.
      2. _q18_threshold_kernel — Triton fused threshold filter over ~1.5M
         group sums (one 24 MB HBM pass, compact write via cumsum).

    The cuDF groupby avoids sorting 60M int64 keys — the dominant cost in
    the reference implementation. Hash-based groupby is O(N) vs O(N log N).
    """
    device = l_orderkey.device

    # Use cuDF hash-based groupby: O(N), much faster than sort-based unique
    # Convert tensors back to cudf Series (zero-copy via cupy)
    import cupy as cp
    cp_orderkey = cp.asarray(l_orderkey)
    cp_quantity = cp.asarray(l_quantity)

    s_orderkey = cudf.Series(cp_orderkey, name="l_orderkey")
    s_quantity = cudf.Series(cp_quantity, name="l_quantity")

    df_tmp = cudf.DataFrame({"l_orderkey": s_orderkey, "l_quantity": s_quantity})
    grouped = df_tmp.groupby("l_orderkey", sort=False)["l_quantity"].sum().reset_index()
    # grouped has columns: l_orderkey, l_quantity

    # Convert group results to tensors (zero-copy via cupy)
    keys_t = torch.as_tensor(grouped["l_orderkey"].to_cupy(), dtype=torch.int64)
    sums_t = torch.as_tensor(grouped["l_quantity"].to_cupy(), dtype=torch.float64)

    # Triton fused threshold filter
    big_keys, big_sums = _launch_threshold(keys_t, sums_t, qty_threshold)

    # unique_keys: return all group keys (used as dummy by run_query)
    return big_keys, big_sums, keys_t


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
    Description: TPC-H Q18 — finds the top 100 customers with the largest-quantity orders.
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
