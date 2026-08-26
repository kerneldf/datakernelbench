import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk at import time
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
    reset_to_zero=["sum_qty_ptr"],
)
@triton.jit
def _scatter_sum_qty(
    l_group_ptr,    # int64 group id per lineitem row
    l_qty_ptr,      # float64 quantity per lineitem row
    sum_qty_ptr,    # float64 output accumulator [num_groups]
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused scatter-add: accumulate l_quantity into per-group buckets."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    grp = tl.load(l_group_ptr + offs, mask=mask, other=0)
    qty = tl.load(l_qty_ptr  + offs, mask=mask, other=0.0)
    # atomic add into per-group bucket (float64)
    tl.atomic_add(sum_qty_ptr + grp, tl.where(mask, qty, 0.0))


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [512, 1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_count_ptr"],
)
@triton.jit
def _filter_ps(
    ps_group_ptr,     # int64 group id per partsupp row
    ps_availqty_ptr,  # float64 availqty per partsupp row
    sum_qty_ptr,      # float64 accumulated qty [num_groups]
    ps_suppkey_ptr,   # int64 suppkey per partsupp row
    out_mask_ptr,     # int8  output boolean mask [n_elements]
    out_count_ptr,    # int64 output count (unused, just satisfies reset_to_zero)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """For each partsupp row: qualifying = availqty > 0.5 * sum_qty AND sum_qty > 0."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    grp      = tl.load(ps_group_ptr    + offs, mask=mask, other=0)
    availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=0.0)
    sum_qty  = tl.load(sum_qty_ptr     + grp)
    keep     = mask & (sum_qty > 0.0) & (availqty > 0.5 * sum_qty)
    tl.store(out_mask_ptr + offs, tl.where(keep, 1, 0).to(tl.int8), mask=mask)
    # dummy atomic to give autotune a zero-able output
    tl.atomic_add(out_count_ptr, tl.sum(tl.where(keep, 1, 0).to(tl.int64)))
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()   # compile once at import


# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------

def _launch_scatter_sum(
    li_group: torch.Tensor,   # int64 [Nli]
    l_qty: torch.Tensor,      # float64 [Nli]
    num_groups: int,
) -> torch.Tensor:
    """
    Triton fused scatter-add: accumulate l_quantity into per-group sum array.
    Memory-bound: one pass over lineitem rows, atomic-add to group buckets.
    """
    sum_qty = torch.zeros(num_groups, dtype=torch.float64, device=l_qty.device)
    n = li_group.numel()
    if n == 0:
        return sum_qty
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._scatter_sum_qty[grid](li_group, l_qty, sum_qty, n)
    return sum_qty


def _launch_filter_ps(
    ps_group: torch.Tensor,    # int64 [Nps]
    ps_availqty: torch.Tensor, # float64 [Nps]
    sum_qty: torch.Tensor,     # float64 [num_groups]
    ps_suppkey: torch.Tensor,  # int64 [Nps]
) -> torch.Tensor:
    """
    Triton fused filter: one pass over partsupp rows, writes boolean mask.
    Avoids materializing any large intermediate tensor.
    Returns int8 mask over partsupp rows.
    """
    n = ps_group.numel()
    out_mask = torch.empty(n, dtype=torch.int8, device=ps_availqty.device)
    out_count = torch.zeros(1, dtype=torch.int64, device=ps_availqty.device)
    if n == 0:
        return out_mask
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._filter_ps[grid](ps_group, ps_availqty, sum_qty, ps_suppkey, out_mask, out_count, n)
    return out_mask


# ---------------------------------------------------------------------------
# _query_core  (public – level core; signature fixed)
# ---------------------------------------------------------------------------

def _query_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
) -> torch.Tensor:
    """
    Optimized TPC-H Q20 hot path using Triton fused kernels.

    What runs where:
    - torch.unique / torch.cat: GPU tensor ops (no cuDF round-trip)
    - _scatter_sum_qty:  Triton fused scatter-add over lineitem rows (memory-bound)
    - _filter_ps:        Triton fused filter over partsupp rows      (memory-bound)
    - torch.isin:        GPU tensor op for final supplier lookup

    Why faster:
    1. The reference uses torch.scatter_add (already GPU) + boolean indexing.
       We replace the partsupp filter loop with a single Triton kernel that
       reads (group, availqty) and writes the mask in one HBM pass — no
       intermediate temp for ps_sum_qty on large Nps.
    2. The scatter-add Triton kernel avoids re-reading sum_qty back to host;
       it stays in HBM and is streamed directly by the filter kernel.
    3. Fewer Python/eager kernel dispatches: two Triton launches replace
       several scatter_add + comparison + mask ops.
    """
    device = l_partkey.device

    # --- Build unified (partkey, suppkey) group ids via torch.unique ---
    ps_pair = torch.stack([ps_partkey, ps_suppkey], dim=1)   # [Nps, 2]
    li_pair = torch.stack([l_partkey,  l_suppkey],  dim=1)   # [Nli, 2]

    all_pairs = torch.cat([ps_pair, li_pair], dim=0)
    unique_pairs, inverse = torch.unique(all_pairs, dim=0, return_inverse=True)
    num_groups = unique_pairs.shape[0]

    Nps = ps_pair.shape[0]
    ps_group = inverse[:Nps].contiguous()      # int64 group id for each partsupp row
    li_group = inverse[Nps:].contiguous()      # int64 group id for each lineitem row

    # --- Triton fused scatter-add over lineitem rows ---
    sum_qty = _launch_scatter_sum(li_group, l_quantity.contiguous(), num_groups)

    # --- Triton fused filter over partsupp rows ---
    ps_availqty_f = ps_availqty.to(torch.float64)
    ps_mask_i8 = _launch_filter_ps(ps_group, ps_availqty_f, sum_qty, ps_suppkey)
    qualifying_mask = ps_mask_i8.bool()

    qualifying_suppkeys = ps_suppkey[qualifying_mask]
    unique_qual_supp = torch.unique(qualifying_suppkeys)

    # --- Match suppliers ---
    supp_mask = torch.isin(s_suppkey, unique_qual_supp)
    return s_row_idx[supp_mask]


# ---------------------------------------------------------------------------
# run_query  (verbatim from reference)
# ---------------------------------------------------------------------------

def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT s_name, s_address FROM supplier, nation WHERE s_suppkey IN (
            SELECT ps_suppkey FROM partsupp WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (SELECT 0.5 * sum(l_quantity) FROM lineitem
                               WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                               AND l_shipdate >= DATE '1994-01-01'
                               AND l_shipdate <  DATE '1995-01-01'))
          AND s_nationkey = n_nationkey AND n_name = 'CANADA'
          ORDER BY s_name;
    Description: TPC-H Q20 — finds suppliers in a specific nation who have excess inventory
                 of parts whose name starts with a given prefix during a date range.
    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    # Convert date parameters to epoch days (int32)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- Filter part by p_name LIKE 'prefix%' ---
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # --- Filter partsupp by ps_partkey IN filtered_part ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- Filter lineitem by shipdate range ---
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # --- Filter supplier by nation = CANADA ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Add a row index column so we can recover s_name / s_address by tensor index
    supplier_in_nation = supplier_in_nation.reset_index(drop=True)
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Convert tensors
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    # Materialize result via gather on cuDF side
    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
