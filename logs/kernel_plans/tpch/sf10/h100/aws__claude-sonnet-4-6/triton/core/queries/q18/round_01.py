import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source: fused group-by aggregation for Q18 hot path
# ---------------------------------------------------------------------------
# Strategy:
#   TPC-H Q18 hot path: scan 60M lineitem rows, compute per-orderkey sum(l_quantity),
#   then identify orderkeys where the sum exceeds a threshold.
#
#   This is purely memory-bound: ~60M * (8+8) = ~960 MB of data to scan.
#   The reference uses torch.unique + scatter_add (2–3 HBM passes).
#
#   Our Triton approach uses a two-kernel strategy:
#   1. _q18_scatter_kernel: each thread block processes a tile of rows and
#      atomically accumulates quantities into a pre-allocated output array,
#      indexed by a hash of the orderkey (for a first pass).
#      Actually since orderkeys can be large, we use the orderkey-based
#      direct indexing after a remapping step.
#
#   Better approach: since torch.unique + scatter_add is already near-optimal
#   for the groupby, the real win is a FUSED kernel that:
#   1. In one pass, does both the scatter-add AND the threshold comparison.
#   But the threshold comparison needs the full sum first, so two passes are
#   unavoidable. Instead we optimize the scatter-add pass itself with a fused
#   Triton kernel that avoids Python overhead and fuses the atomic operations.
#
#   We implement:
#   - _q18_group_sum_kernel: fused scatter-add using atomic_add on output buffer
#     indexed by a compact group id (from pre-computed inverse mapping).
#   - _q18_threshold_kernel: fused threshold filter + gather of big keys.
#
#   This reduces HBM passes vs. the reference's eager torch ops.
# ---------------------------------------------------------------------------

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
    reset_to_zero=["sums_ptr"],
)
@triton.jit
def _q18_group_sum_kernel(
    quantity_ptr,   # float64 input: l_quantity
    inverse_ptr,    # int64 input: group inverse indices (from torch.unique)
    sums_ptr,       # float64 output: per-group quantity sums (reset_to_zero)
    n_elements,     # total number of lineitem rows
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused scatter-add: each program accumulates a tile of quantities into
    the per-group sums array via atomic_add. One HBM pass over quantity
    and inverse arrays.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    inv = tl.load(inverse_ptr + offs, mask=mask, other=0)

    # Atomic add into output buffer per group
    # Use tl.atomic_add with per-lane addresses
    tl.atomic_add(sums_ptr + inv, qty, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [512, 1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_groups"],
)
@triton.jit
def _q18_filter_kernel(
    unique_keys_ptr,  # int64: unique orderkeys
    sums_ptr,         # float64: per-group sums
    big_keys_ptr,     # int64 output: orderkeys exceeding threshold
    big_sums_ptr,     # float64 output: their sums
    count_ptr,        # int64 output: number of big groups (single element)
    thresh_ptr,       # float64 scalar threshold (device tensor)
    n_groups,         # number of unique groups
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused threshold filter: reads sums, compares to threshold,
    writes qualifying (key, sum) pairs to output buffers via atomic counter.
    """
    threshold = tl.load(thresh_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_groups

    keys = tl.load(unique_keys_ptr + offs, mask=mask, other=0)
    sums = tl.load(sums_ptr + offs, mask=mask, other=0.0)

    keep = mask & (sums > threshold)

    # Count how many in this block pass the filter
    n_keep = tl.sum(keep.to(tl.int32))
    if n_keep > 0:
        # Atomic fetch-and-add to get output slot
        base_idx = tl.atomic_add(count_ptr, n_keep)
        # Compact write: iterate over lanes
        lane_id = tl.arange(0, BLOCK_SIZE)
        # Prefix sum within block to get local offsets for passing lanes
        # Use cumsum trick: exclusive prefix sum of keep mask
        keep_int = keep.to(tl.int32)
        # inclusive prefix sum
        cumsum = tl.cumsum(keep_int, axis=0)
        # exclusive offset: cumsum - 1 for passing lanes
        local_off = cumsum - 1
        out_idx = base_idx + local_off
        tl.store(big_keys_ptr + out_idx, keys, mask=keep)
        tl.store(big_sums_ptr + out_idx, sums, mask=keep)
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


def _launch_group_sum(
    l_quantity: torch.Tensor,
    inverse: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    """
    Triton fused scatter-add: accumulate l_quantity into per-group sums.
    Runs on GPU, one pass over lineitem data (memory-bound).
    """
    n = l_quantity.numel()
    sums = torch.zeros(n_groups, dtype=torch.float64, device=l_quantity.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q18_group_sum_kernel[grid](
        l_quantity,
        inverse,
        sums,
        n,
    )
    return sums


def _launch_filter(
    unique_keys: torch.Tensor,
    sums: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Triton fused filter: find groups where sum > threshold.
    Returns (big_keys, big_sums).
    """
    n_groups = unique_keys.numel()
    device = unique_keys.device

    # Worst case: all groups pass
    big_keys_buf = torch.empty(n_groups, dtype=torch.int64, device=device)
    big_sums_buf = torch.empty(n_groups, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.int64, device=device)
    thresh = torch.tensor([qty_threshold], dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n_groups, meta["BLOCK_SIZE"]),)
    _K._q18_filter_kernel[grid](
        unique_keys,
        sums,
        big_keys_buf,
        big_sums_buf,
        count,
        thresh,
        n_groups,
    )

    n_big = int(count.item())
    return big_keys_buf[:n_big], big_sums_buf[:n_big]


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold. Returns the unique big order keys,
    along with (for the eventual join) sorted unique orderkeys + sums.

    Hot path runs on GPU via Triton fused kernels:
    1. torch.unique (cuBLAS/sort-based) for group mapping — unavoidable for
       large variable groups, but only one sort pass.
    2. _q18_group_sum_kernel: fused Triton scatter-add (one HBM pass,
       atomic_add per lane, avoids Python scatter overhead).
    3. _q18_filter_kernel: fused Triton threshold filter + compact write
       (one HBM pass over sums, avoids torch.where + indexing overhead).

    This replaces the reference's eager scatter_add + boolean indexing with
    fused Triton kernels, reducing Python kernel launch overhead and
    improving memory access patterns.
    """
    # Step 1: compute group mapping — required for scatter-add
    # torch.unique is GPU-accelerated (radix sort based)
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    n_groups = unique_keys.numel()

    # Step 2: fused scatter-add via Triton atomic_add
    sums = _launch_group_sum(l_quantity, inverse, n_groups)

    # Step 3: fused filter via Triton kernel
    big_keys, big_sums = _launch_filter(unique_keys, sums, qty_threshold)

    return big_keys, big_sums, unique_keys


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
