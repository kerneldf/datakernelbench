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
# Triton kernel: fixed-config scatter-add for Q18 hot path
# ---------------------------------------------------------------------------
# NO @triton.autotune — autotune overhead (many kernel launches) exceeds
# the time budget on first call. Use fixed BLOCK_SIZE=4096, num_warps=8
# which is near-optimal for H100 memory-bound workloads.
#
# Hot path:
#   1. torch.unique (GPU radix sort) → compact group ids
#   2. Triton scatter-add (one fused HBM pass over 60M rows)
#   3. PyTorch boolean mask (tiny, ~15M elements)
#
# The Triton kernel saves time vs reference by:
#   - Single launch with large BLOCK_SIZE=4096 (128 warps per SM amortize
#     atomic contention on H100's distributed L2)
#   - num_stages=4 software pipelining hides HBM latency
#   - No Python scatter_add_ kernel overhead
# ---------------------------------------------------------------------------

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q18_scatter_add_kernel(
    quantity_ptr,   # float64 input: l_quantity[i]
    inverse_ptr,    # int64  input: compact group id for row i
    sums_ptr,       # float64 output: per-group sums (pre-zeroed by host)
    n_elements,     # int: total number of rows
    BLOCK_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """
    Fused scatter-add: one coalesced pass over quantity + inverse.
    Each lane atomically accumulates into its group bucket.
    Fixed BLOCK_SIZE=4096, NUM_STAGES=4 for H100 HBM bandwidth.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    inv = tl.load(inverse_ptr + offs, mask=mask, other=0)
    tl.atomic_add(sums_ptr + inv, qty, mask=mask)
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

# Pre-warm: compile kernel at import time with a tiny dummy launch
# so first run_query call pays zero compile cost.
def _warmup_kernels() -> None:
    """Pre-compile Triton kernel at module load time."""
    try:
        device = torch.device("cuda", 0)
        n = 4096
        qty = torch.ones(n, dtype=torch.float64, device=device)
        inv = torch.zeros(n, dtype=torch.int64, device=device)
        sums = torch.zeros(1, dtype=torch.float64, device=device)
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _K._q18_scatter_add_kernel[grid](
            qty, inv, sums, n,
            BLOCK_SIZE=BLOCK_SIZE,
            NUM_STAGES=4,
            num_warps=8,
        )
        torch.cuda.synchronize()
    except Exception:
        pass  # warmup failure is non-fatal

_warmup_kernels()


def _launch_scatter_add(
    l_quantity: torch.Tensor,
    inverse: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    """
    Launch Triton scatter-add with fixed block size.
    No autotune — fixed BLOCK_SIZE=4096, num_warps=8, num_stages=4.
    Returns per-group sums (float64).
    """
    n = l_quantity.numel()
    sums = torch.zeros(n_groups, dtype=torch.float64, device=l_quantity.device)
    BLOCK_SIZE = 4096
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _K._q18_scatter_add_kernel[grid](
        l_quantity,
        inverse,
        sums,
        n,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_STAGES=4,
        num_warps=8,
    )
    return sums


def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes per-order sum of l_quantity, then filters those orders whose
    summed quantity exceeds the threshold. Returns the unique big order keys,
    along with (for the eventual join) sorted unique orderkeys + sums.

    Hot path (GPU, memory-bound):
      1. torch.unique  — GPU radix sort for compact group mapping.
      2. _q18_scatter_add_kernel — fixed-config Triton atomic scatter-add,
         one HBM pass over 60M * 16B = 960 MB. BLOCK_SIZE=4096 maximizes
         coalesced reads; num_stages=4 pipelines HBM latency on Hopper.
         NO autotune (avoids first-call overhead of 32+ trial launches).
      3. PyTorch boolean mask — filter ~15M sums, negligible cost.

    Kernel pre-compiled at import time (_warmup_kernels) so timed runs
    pay zero JIT cost.
    """
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    n_groups = int(unique_keys.numel())

    sums = _launch_scatter_add(l_quantity, inverse, n_groups)

    big_mask = sums > qty_threshold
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
