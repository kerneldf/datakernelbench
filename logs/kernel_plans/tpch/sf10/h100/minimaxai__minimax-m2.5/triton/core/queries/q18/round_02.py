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
        for w in [4, 8]
    ],
    key=["n_groups"],
    reset_to_zero=[],
)
@triton.jit
def _group_sum_kernel(sorted_qty_ptr, starts_ptr, ends_ptr, out_ptr, n_groups, BLOCK_SIZE: tl.constexpr):
    """Per‑group sum of quantity for the sorted order‑key array.

    Each program (thread block) processes exactly one group (one unique order key).
    The group is defined by the start (inclusive) and end (exclusive) indices
    stored in starts_ptr and ends_ptr. The kernel loads the quantity values
    in chunks of BLOCK_SIZE and accumulates the sum using a simple loop.
    """
    gid = tl.program_id(0)

    # Load start and end indices for this group (int64)
    start = tl.load(starts_ptr + gid)
    end   = tl.load(ends_ptr   + gid)

    # Accumulate sum over the group's segment - explicitly typed as float64
    sum_val = tl.cast(0.0, tl.float64)
    # Loop over the segment in increments of BLOCK_SIZE
    for offset in range(0, end - start, BLOCK_SIZE):
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < (end - start - offset)
        idx  = start + offset + offs
        # Load quantity values (float64) – mask out-of‑range elements
        vals = tl.load(sorted_qty_ptr + idx, mask=mask, other=0.0)
        # Add the chunk sum to the accumulator
        sum_val += tl.sum(vals)

    # Write the final sum to global memory
    tl.store(out_ptr + gid, sum_val)
'''

def _load_kernels():
    """Write the Triton kernel source to a temporary file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    # Ensure linecache picks up the newly written file
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load the Triton kernels once at module import time
_K = _load_kernels()

# -------------------------------------------------------------------------
# Core compute – replaces the reference's unique + scatter_add with a sort‑based
# approach and a fused Triton kernel for per‑group reduction.
# -------------------------------------------------------------------------
def _query_core(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per‑order sum of l_quantity, filter orders whose summed quantity
    exceeds qty_threshold, and return the filtered order keys, the corresponding
    sums, and the sorted list of all unique order keys.

    The hot path (group aggregation) runs entirely in a single Triton launch,
    avoiding the overhead of multiple torch primitives and atomic contention.
    """
    # ------------------------------------------------------------------
    # 1) Sort lineitem rows by order key – this yields a dense, sorted
    #    representation that makes identifying groups cheap.
    # ------------------------------------------------------------------
    sorted_keys, indices = torch.sort(l_orderkey)
    sorted_qty = l_quantity[indices]

    # ------------------------------------------------------------------
    # 2) Locate group boundaries (start index of each distinct order key).
    #    The first row is always a group start; afterwards a new group starts
    #    whenever the current key differs from the previous one.
    # ------------------------------------------------------------------
    N = sorted_keys.shape[0]

    # Boolean mask marking group starts
    mask_start = torch.empty(N, dtype=torch.bool, device=sorted_keys.device)
    mask_start[0] = True
    mask_start[1:] = sorted_keys[1:] != sorted_keys[:-1]

    # Indices of group starts (int64)
    group_starts = torch.nonzero(mask_start, as_tuple=False).squeeze(-1).to(torch.int64)
    num_groups = group_starts.shape[0]

    # ------------------------------------------------------------------
    # 3) Compute end indices (start of next group, or N for the last group).
    # ------------------------------------------------------------------
    group_ends = torch.empty(num_groups, dtype=torch.int64, device=group_starts.device)
    group_ends[:-1] = group_starts[1:]
    group_ends[-1] = N

    # ------------------------------------------------------------------
    # 4) Sorted unique keys are simply the keys at the start positions.
    # ------------------------------------------------------------------
    unique_keys = sorted_keys[group_starts]

    # ------------------------------------------------------------------
    # 5) Allocate output array for per‑group sums and invoke the Triton
    #    kernel. Each block computes the sum for one group.
    # ------------------------------------------------------------------
    group_sums = torch.zeros(num_groups, dtype=torch.float64, device=l_orderkey.device)

    # One block per group; block size is chosen by the autotuner.
    grid = (num_groups,)
    _K._group_sum_kernel[grid](
        sorted_qty,
        group_starts,
        group_ends,
        group_sums,
        num_groups,
    )

    # ------------------------------------------------------------------
    # 6) Filter groups whose sum exceeds the supplied threshold.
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
