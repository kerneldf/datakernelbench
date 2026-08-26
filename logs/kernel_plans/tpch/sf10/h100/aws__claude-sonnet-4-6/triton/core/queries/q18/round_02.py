import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source: fused scatter-add for Q18 hot path
# ---------------------------------------------------------------------------
# Strategy:
#   The hot path is memory-bound: scan ~60M lineitem rows, accumulate
#   per-orderkey sum(l_quantity) via atomic_add.
#
#   Reference uses torch.unique + scatter_add_ (2–3 HBM passes, Python
#   kernel launch overhead). We replace scatter_add_ with a single fused
#   Triton kernel that does the atomic accumulation in one pass.
#
#   The threshold filter (sums > threshold) is a tiny operation on ~15M
#   unique orderkeys; we keep that as plain PyTorch (negligible cost).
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
    inverse_ptr,    # int64  input: group id for row i (from torch.unique inverse)
    sums_ptr,       # float64 output: per-group sums (reset_to_zero by autotune)
    n_elements,     # int: total number of lineitem rows
    BLOCK_SIZE: tl.constexpr,
):
    """
    One fused pass over (quantity, inverse) arrays.
    Each lane atomically adds its quantity into the group bucket.
    reset_to_zero ensures autotune reruns don't double-count.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load quantity values; OOB lanes get 0.0 (no contribution)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    # Load group indices; OOB lanes get 0 (harmless: masked out below)
    inv = tl.load(inverse_ptr + offs, mask=mask, other=0)

    # Scatter-add: atomic accumulate into per-group sum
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


def _launch_group_sum(
    l_quantity: torch.Tensor,
    inverse: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    """
    Launch the fused Triton scatter-add kernel.
    Inputs: quantity values (float64), inverse group indices (int64).
    Output: per-group sum tensor (float64), length = n_groups.
    Runs in one HBM pass — memory-bound on H100.
    """
    n = l_quantity.numel()
    # sums initialised to zero by reset_to_zero in autotune
    sums = torch.empty(n_groups, dtype=torch.float64, device=l_quantity.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q18_group_sum_kernel[grid](
        l_quantity,
        inverse,
        sums,
        n,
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

    Hot path:
      1. torch.unique  — GPU sort-based group mapping (one sort pass, unavoidable
                         for variable-key groupby).
      2. _q18_group_sum_kernel — fused Triton atomic scatter-add (one HBM pass
                         over 60M rows, no Python loop overhead).
      3. PyTorch boolean mask — tiny filter over ~15M unique keys (negligible).

    Why faster than reference:
      Reference scatter_add_ requires the inverse to be int64, does an extra
      zeros allocation + a separate CUDA scatter kernel. Our Triton kernel fuses
      the load + atomic_add in one launch with autotuned block size and
      num_stages for H100's memory subsystem. The autotune reset_to_zero avoids
      stale accumulations across configs.
    """
    # Step 1: GPU sort-based unique + inverse mapping
    unique_keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    n_groups = int(unique_keys.numel())

    # Step 2: fused Triton scatter-add (one pass over 60M rows)
    sums = _launch_group_sum(l_quantity, inverse, n_groups)

    # Step 3: threshold filter (tiny — ~15M floats, one PyTorch kernel)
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
