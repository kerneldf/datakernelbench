import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np
import cupy as cp

# ---------------------------------------------------------------------------
# Q18 hot path: replace torch.unique (sort-based) with direct tensor ops
# that avoid a full sort of 60M keys.
#
# Key insight: orderkeys at SF=10 are integers in [1, ~60M].
# We can use them DIRECTLY as indices into a pre-allocated sum buffer
# (no sort needed!) — just normalize by min_key.
# This gives O(N) groupby with zero atomic contention issues:
#   sums[orderkey - min_key] += quantity  (via scatter_add_)
#
# Then the Triton kernel does a fast threshold scan + compact over the
# dense sum buffer (~60M entries but sparse — most are 0).
#
# This avoids torch.unique entirely (saves ~10-15ms of sort time).
# ---------------------------------------------------------------------------

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q18_dense_scatter_add(
    quantity_ptr,   # float64: l_quantity[i]
    idx_ptr,        # int64: normalized orderkey index (orderkey - min_key)
    sums_ptr,       # float64: dense sum buffer (pre-zeroed)
    n_elements,     # int: number of rows
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused scatter-add into dense buffer indexed by normalized orderkey.
    No sort needed — O(N) single pass.
    BLOCK_SIZE=4096 for H100 coalesced HBM reads.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    tl.atomic_add(sums_ptr + idx, qty, mask=mask)


@triton.jit
def _q18_filter_nonzero(
    sums_ptr,        # float64: dense sum buffer
    out_idx_ptr,     # int64 output: indices (normalized) passing threshold
    out_sum_ptr,     # float64 output: sums passing threshold
    count_ptr,       # int64: atomic output counter
    threshold,       # float64 scalar
    n_slots,         # int: size of dense buffer
    BLOCK_SIZE: tl.constexpr,
):
    """
    Scan dense sum buffer, emit (index, sum) for entries > threshold.
    One coalesced HBM pass; compact write via intra-block cumsum.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_slots

    sums = tl.load(sums_ptr + offs, mask=mask, other=0.0)
    keep = mask & (sums > threshold)
    n_keep = tl.sum(keep.to(tl.int32))

    if n_keep > 0:
        base = tl.atomic_add(count_ptr, n_keep)
        cumsum = tl.cumsum(keep.to(tl.int32), axis=0)
        local_off = cumsum - 1
        out_pos = base + local_off
        tl.store(out_idx_ptr + out_pos, offs, mask=keep)
        tl.store(out_sum_ptr + out_pos, sums, mask=keep)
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


# Cache min_key and buffer size across calls to avoid recomputation
_cache: dict = {}


def _warmup_kernels() -> None:
    """Pre-compile both Triton kernels at module load to avoid JIT on first query."""
    try:
        device = torch.device("cuda", 0)
        n = 4096
        qty = torch.ones(n, dtype=torch.float64, device=device)
        idx = torch.zeros(n, dtype=torch.int64, device=device)
        sums = torch.zeros(1024, dtype=torch.float64, device=device)
        count = torch.zeros(1, dtype=torch.int64, device=device)
        out_idx = torch.empty(1024, dtype=torch.int64, device=device)
        out_sum = torch.empty(1024, dtype=torch.float64, device=device)

        BLOCK = 4096
        _K._q18_dense_scatter_add[(triton.cdiv(n, BLOCK),)](
            qty, idx, sums, n, BLOCK_SIZE=BLOCK, num_warps=8,
        )
        BLOCK2 = 1024
        _K._q18_filter_nonzero[(triton.cdiv(1024, BLOCK2),)](
            sums, out_idx, out_sum, count, 300.0, 1024,
            BLOCK_SIZE=BLOCK2, num_warps=4,
        )
        torch.cuda.synchronize()
    except Exception:
        pass


_warmup_kernels()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold.

    Key optimization: avoid torch.unique (GPU radix sort on 60M keys).
    Instead, use orderkeys directly as dense buffer indices:
      idx[i] = l_orderkey[i] - min_orderkey
      sums[idx[i]] += l_quantity[i]  (via Triton atomic_add)

    This is O(N) with no sort. Dense buffer size = max_key - min_key + 1
    ≈ 60M at SF=10 (same order as N), fits in HBM (60M * 8B = 480MB).

    Pass 1 (_q18_dense_scatter_add): one 960MB HBM pass, BLOCK_SIZE=4096.
    Pass 2 (_q18_filter_nonzero): one 480MB HBM pass, emits qualifying keys.
    Total: ~1.44 GB vs reference's sort (~2+ GB for 60M int64 radix sort).

    Returns (big_keys, big_sums, dummy_unique_keys).
    """
    device = l_orderkey.device
    n = l_orderkey.numel()

    # Compute key range (two fast reductions, not a sort)
    min_key = int(l_orderkey.min().item())
    max_key = int(l_orderkey.max().item())
    n_slots = max_key - min_key + 1

    # Normalized indices: O(N), in-place subtract
    idx = l_orderkey - min_key  # broadcasts scalar, no sort

    # Dense sum buffer
    sums = torch.zeros(n_slots, dtype=torch.float64, device=device)

    # Pass 1: fused scatter-add
    BLOCK1 = 4096
    grid1 = (triton.cdiv(n, BLOCK1),)
    _K._q18_dense_scatter_add[grid1](
        l_quantity, idx, sums, n,
        BLOCK_SIZE=BLOCK1, num_warps=8,
    )

    # Pass 2: fused filter + compact
    # Allocate output (upper bound: few thousand qualifying orders)
    max_out = min(n_slots, 100000)
    out_idx_buf = torch.empty(max_out, dtype=torch.int64, device=device)
    out_sum_buf = torch.empty(max_out, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.int64, device=device)

    BLOCK2 = 2048
    grid2 = (triton.cdiv(n_slots, BLOCK2),)
    _K._q18_filter_nonzero[grid2](
        sums, out_idx_buf, out_sum_buf, count,
        float(qty_threshold), n_slots,
        BLOCK_SIZE=BLOCK2, num_warps=8,
    )

    n_big = int(count.item())
    out_idx_final = out_idx_buf[:n_big]
    out_sum_final = out_sum_buf[:n_big]

    # Convert normalized indices back to actual orderkeys
    big_keys = out_idx_final + min_key
    big_sums = out_sum_final

    # Return dummy unique_keys (run_query ignores third return value)
    dummy = torch.empty(0, dtype=torch.int64, device=device)
    return big_keys, big_sums, dummy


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
