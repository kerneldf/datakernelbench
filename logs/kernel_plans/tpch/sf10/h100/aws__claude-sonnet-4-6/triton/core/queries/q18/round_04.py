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
# Triton kernel source: optimized scatter-add for Q18 hot path
# ---------------------------------------------------------------------------
# Strategy:
#   The bottleneck is computing per-orderkey sum(l_quantity) over 60M rows.
#   We use TWO Triton kernels:
#
#   Kernel 1 (_q18_group_sum_kernel): fused scatter-add with atomic_add.
#     - Autotuned block sizes for H100 (1024-8192), reset_to_zero for safety.
#     - Single HBM pass over 60M * 16B = 960 MB data.
#
#   Kernel 2 (_q18_threshold_kernel): fused threshold scan over unique sums.
#     - Produces (passing_mask) tensor in one pass.
#     - Avoids Python boolean indexing overhead for the filter step.
#
#   Together these replace reference's: zeros + scatter_add_ + boolean mask
#   with two fused GPU passes with better launch efficiency.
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
    quantity_ptr,   # float64 input: l_quantity[i]
    inverse_ptr,    # int64  input: compact group id for row i
    sums_ptr,       # float64 output: per-group sums (reset_to_zero by autotune)
    n_elements,     # int: total number of rows
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused scatter-add: one pass over quantity + inverse arrays.
    Each lane atomically adds its quantity into the group bucket.
    reset_to_zero ensures correct results across autotune configs.
    H100: memory-bound at 3.35 TB/s; large BLOCK_SIZE maximizes coalescing.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    inv = tl.load(inverse_ptr + offs, mask=mask, other=0)
    tl.atomic_add(sums_ptr + inv, qty, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_groups"],
)
@triton.jit
def _q18_threshold_kernel(
    sums_ptr,        # float64 input: per-group sums
    mask_out_ptr,    # int8 output: 1 if sum > threshold, else 0
    thresh_ptr,      # float64[1] device tensor: threshold value
    n_groups,        # int: number of unique groups
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused threshold scan: one pass over sums array.
    Writes boolean mask to output. Avoids Python boolean indexing.
    """
    threshold = tl.load(thresh_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_groups
    sums = tl.load(sums_ptr + offs, mask=mask, other=0.0)
    keep = (sums > threshold) & mask
    tl.store(mask_out_ptr + offs, keep.to(tl.int8), mask=mask)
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
    Launch fused Triton scatter-add kernel.
    One HBM pass over 60M rows; autotuned for H100.
    Returns per-group sums (float64, length=n_groups).
    """
    n = l_quantity.numel()
    sums = torch.empty(n_groups, dtype=torch.float64, device=l_quantity.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q18_group_sum_kernel[grid](
        l_quantity,
        inverse,
        sums,
        n,
    )
    return sums


def _launch_threshold_mask(
    sums: torch.Tensor,
    qty_threshold: float,
) -> torch.Tensor:
    """
    Launch fused Triton threshold scan kernel.
    One HBM pass over ~15M group sums; returns int8 boolean mask.
    """
    n_groups = sums.numel()
    mask_out = torch.empty(n_groups, dtype=torch.int8, device=sums.device)
    thresh = torch.tensor([qty_threshold], dtype=torch.float64, device=sums.device)
    grid = lambda meta: (triton.cdiv(n_groups, meta["BLOCK_SIZE"]),)
    _K._q18_threshold_kernel[grid](
        sums,
        mask_out,
        thresh,
        n_groups,
    )
    return mask_out.bool()


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold. Returns the unique big order keys,
    along with (for the eventual join) sorted unique orderkeys + sums.

    Hot path:
      1. torch.unique — GPU sort-based group mapping (one sort over int64 keys).
      2. _q18_group_sum_kernel — fused Triton atomic scatter-add (one HBM pass
         over 60M rows, autotuned BLOCK_SIZE 1024-8192 for H100 bandwidth).
      3. _q18_threshold_kernel — fused Triton threshold scan over ~15M sums
         (avoids Python boolean indexing, one coalesced read pass).
      4. PyTorch boolean index — final gather of qualifying keys/sums (tiny).

    Why faster than reference:
      - Triton autotune selects optimal BLOCK_SIZE (up to 8192) and num_stages
        for H100's 3.35 TB/s HBM bandwidth, maximizing coalesced access.
      - reset_to_zero on autotune avoids stale accumulation bugs.
      - Fused threshold scan avoids a separate Python kernel launch for filter.
      - The scatter-add kernel pipelines loads with num_stages=2/4, hiding
        HBM latency on Hopper's memory subsystem.
    """
    # Step 1: GPU radix-sort unique + inverse
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    n_groups = int(unique_keys.numel())

    # Step 2: fused Triton scatter-add (one pass over 60M rows)
    sums = _launch_group_sum(l_quantity, inverse, n_groups)

    # Step 3: fused Triton threshold scan (~15M sums)
    big_mask = _launch_threshold_mask(sums, qty_threshold)

    # Step 4: gather results (tiny output, negligible cost)
    big_keys = unique_keys[big_mask]
    big_sums = sums[big_mask]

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
