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
# Triton kernel source: hash-table based groupby for Q18 hot path
# ---------------------------------------------------------------------------
# Strategy:
#   Replace torch.unique (GPU radix sort ~O(N log N)) + scatter_add with
#   a TWO-PASS Triton hash-table groupby:
#
#   Pass 1 (_q18_build_kernel): scan all (orderkey, quantity) rows,
#     insert/accumulate into an open-addressing hash table
#     (key array + sum array), using linear probing with atomic CAS for
#     key insertion and atomic_add for quantity accumulation.
#
#   Pass 2 (_q18_filter_kernel): scan the (small) hash table, emit
#     entries where sum > threshold via a simple boolean mask pass.
#
#   Hash table size: next power-of-2 above ~15M unique keys * load_factor.
#   At SF=10, ~1.5M unique orderkeys in lineitem → table of 4M slots.
#   Table fits in HBM (4M * 16 bytes = 64 MB). Much faster than sort.
#
#   Memory bound analysis:
#     Pass 1: read 60M * 16B (key+qty) = 960 MB; write ~15M * 16B scattered
#     Pass 2: read 4M * 16B = 64 MB, write tiny output
#     vs reference: sort 60M int64 = multiple passes >> 2GB
# ---------------------------------------------------------------------------

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q18_build_kernel(
    orderkey_ptr,   # int64: l_orderkey[i]
    quantity_ptr,   # float64: l_quantity[i]
    ht_keys_ptr,    # int64: hash table keys (init = EMPTY_KEY)
    ht_sums_ptr,    # float64: hash table sums (init = 0.0)
    n_elements,     # int: number of rows
    ht_size,        # int: hash table size (power of 2)
    EMPTY_KEY,      # int64: sentinel for empty slot
    BLOCK_SIZE: tl.constexpr,
):
    """
    Pass 1: build hash table from (orderkey, quantity) pairs.
    Uses open addressing with linear probing.
    Key insertion via atomic_cas; quantity via atomic_add.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    keys = tl.load(orderkey_ptr + offs, mask=mask, other=EMPTY_KEY)
    qtys = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    ht_mask = ht_size - 1  # power-of-2 mask

    # Each lane probes independently
    # Compute initial slot: Fibonacci hashing
    # hash = (key * 2654435761) & ht_mask
    slots = ((keys * 2654435761) & ht_mask)

    # Linear probe loop (unrolled fixed iterations for Triton)
    # We do up to 32 probe steps; for low load factor this is sufficient
    for _ in tl.static_range(32):
        # Load current key at slot
        cur_keys = tl.load(ht_keys_ptr + slots, mask=mask, other=EMPTY_KEY)
        # Case 1: slot is empty -> try to claim it with CAS
        is_empty = mask & (cur_keys == EMPTY_KEY)
        # Case 2: slot has our key already
        is_mine = mask & (cur_keys == keys)
        # If claimed or ours, we can add quantity; stop probing
        done = is_empty | is_mine
        # Attempt CAS on empty slots (lane by lane via mask)
        tl.atomic_cas(ht_keys_ptr + slots, EMPTY_KEY, keys, mask=is_empty)
        # Add quantity for lanes that found their slot
        tl.atomic_add(ht_sums_ptr + slots, qtys, mask=done)
        # Advance probe for lanes still searching
        slots = tl.where(done, slots, (slots + 1) & ht_mask)
        mask = mask & ~done


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [512, 1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["ht_size"],
)
@triton.jit
def _q18_scan_kernel(
    ht_keys_ptr,    # int64: hash table keys
    ht_sums_ptr,    # float64: hash table accumulated sums
    out_keys_ptr,   # int64: output qualifying keys
    out_sums_ptr,   # float64: output qualifying sums
    count_ptr,      # int64: atomic output counter
    thresh_ptr,     # float64[1]: threshold (device tensor)
    EMPTY_KEY,      # int64: sentinel
    ht_size,        # int: hash table size
    BLOCK_SIZE: tl.constexpr,
):
    """
    Pass 2: scan hash table, emit entries where sum > threshold.
    Simple memory-bound scan over the (small) hash table.
    """
    threshold = tl.load(thresh_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < ht_size

    keys = tl.load(ht_keys_ptr + offs, mask=mask, other=EMPTY_KEY)
    sums = tl.load(ht_sums_ptr + offs, mask=mask, other=0.0)

    keep = mask & (keys != EMPTY_KEY) & (sums > threshold)

    n_keep = tl.sum(keep.to(tl.int32))
    if n_keep > 0:
        base = tl.atomic_add(count_ptr, n_keep)
        # compact write using cumsum for local offsets
        keep_i32 = keep.to(tl.int32)
        cumsum = tl.cumsum(keep_i32, axis=0)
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

# Sentinel value for empty hash table slots
_EMPTY_KEY = int(np.int64(-1))


def _next_power_of_2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _launch_q18_hash(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Two-pass Triton hash-table groupby:
      Pass 1: build hash table (atomic CAS + atomic_add).
      Pass 2: scan table, filter sums > threshold.
    Returns (big_keys, big_sums) — no sort required.
    """
    n = l_orderkey.numel()
    device = l_orderkey.device

    # Size hash table at ~2x expected unique keys for low load factor
    # SF=10: ~1.5M unique orderkeys in lineitem; use 4M slots minimum
    # General: estimate ~n/40 unique keys (avg ~40 lines/order), 2x padding
    n_unique_est = max(n // 20, 1 << 20)
    ht_size = _next_power_of_2(n_unique_est * 2)
    # Cap at reasonable size to avoid OOM
    ht_size = min(ht_size, 1 << 25)  # max 32M slots = 256MB + 256MB

    # Allocate hash table
    ht_keys = torch.full((ht_size,), _EMPTY_KEY, dtype=torch.int64, device=device)
    ht_sums = torch.zeros(ht_size, dtype=torch.float64, device=device)

    # Pass 1: build hash table
    BLOCK_SIZE_BUILD = 512  # smaller blocks for atomic-heavy kernel
    n_blocks = triton.cdiv(n, BLOCK_SIZE_BUILD)
    _K._q18_build_kernel[(n_blocks,)](
        l_orderkey,
        l_quantity,
        ht_keys,
        ht_sums,
        n,
        ht_size,
        _EMPTY_KEY,
        BLOCK_SIZE=BLOCK_SIZE_BUILD,
    )

    # Pass 2: scan hash table for entries exceeding threshold
    thresh = torch.tensor([qty_threshold], dtype=torch.float64, device=device)
    # Worst case: all unique keys pass (very rare for Q18 threshold=300)
    n_unique_upper = min(ht_size, n // 5 + 10000)
    out_keys = torch.empty(n_unique_upper, dtype=torch.int64, device=device)
    out_sums = torch.empty(n_unique_upper, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.int64, device=device)

    grid2 = lambda meta: (triton.cdiv(ht_size, meta["BLOCK_SIZE"]),)
    _K._q18_scan_kernel[grid2](
        ht_keys,
        ht_sums,
        out_keys,
        out_sums,
        count,
        thresh,
        _EMPTY_KEY,
        ht_size,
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
    summed quantity exceeds the threshold. Returns the unique big order keys,
    along with (for the eventual join) sorted unique orderkeys + sums.

    Hot path replaces torch.unique (GPU radix sort, O(N log N)) + scatter_add
    with a TWO-PASS Triton open-addressing hash table:

      Pass 1 (_q18_build_kernel): one scan over 60M rows, atomic CAS for key
        insertion + atomic_add for quantity accumulation into ~4M-slot table.
        ~960 MB read, no sort.

      Pass 2 (_q18_scan_kernel): scan ~4M hash table slots (~64 MB), emit
        slots where sum > threshold using fused filter + compact write.

    Total: ~1 GB read vs reference's sort-based ~2+ GB.
    The third return value (unique_keys) is a dummy empty tensor since
    run_query only uses big_keys and big_sums from _query_core.
    """
    big_keys, big_sums = _launch_q18_hash(l_orderkey, l_quantity, qty_threshold)

    # Return dummy unique_keys (run_query ignores the third value)
    dummy_unique = torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
    return big_keys, big_sums, dummy_unique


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
