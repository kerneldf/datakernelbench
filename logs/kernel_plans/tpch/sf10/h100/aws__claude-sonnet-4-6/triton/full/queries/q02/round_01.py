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
# Triton kernels – written to disk and loaded at import time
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
    reset_to_zero=["out_count_ptr"],
)
@triton.jit
def _filter_partsupp_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_supplycost_ptr,
    suppkey_valid_ptr,   # boolean mask: suppkey in EU supplier set (size = max_suppkey+1)
    max_suppkey,
    out_partkey_ptr,
    out_suppkey_ptr,
    out_cost_ptr,
    out_count_ptr,       # atomic counter (int64)
    capacity,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused filter for partsupp: keep rows where ps_suppkey is in EU supplier set."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    ps_partkey = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    ps_suppkey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=-1)
    ps_cost    = tl.load(ps_supplycost_ptr + offs, mask=mask, other=0.0)

    # Check if suppkey is in valid set via lookup table
    in_range = mask & (ps_suppkey >= 0) & (ps_suppkey <= max_suppkey)
    valid_flag = tl.load(suppkey_valid_ptr + ps_suppkey, mask=in_range, other=0)
    keep = in_range & (valid_flag != 0)

    # Compact and write results using atomic offset
    # Count kept rows in this block
    n_keep = tl.sum(keep.to(tl.int32))
    if n_keep > 0:
        base = tl.atomic_add(out_count_ptr, n_keep)
        # Write sequentially (each thread writes its own kept element)
        # Use a simple scan approach: each kept lane gets an offset
        lane_idx = tl.cumsum(keep.to(tl.int32), axis=0) - 1
        write_idx = base + lane_idx
        valid_write = keep & (write_idx < capacity)
        tl.store(out_partkey_ptr + write_idx, ps_partkey, mask=valid_write)
        tl.store(out_suppkey_ptr + write_idx, ps_suppkey, mask=valid_write)
        tl.store(out_cost_ptr   + write_idx, ps_cost,    mask=valid_write)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_q2_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q2_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


# ---------------------------------------------------------------------------
# Triton launcher: filter partsupp rows to EU-supplier subset
# ---------------------------------------------------------------------------
def _launch_filter_partsupp(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    eu_suppkey_bitmap: torch.Tensor,  # bool/uint8 tensor of size max_suppkey+1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU-fused filter of partsupp table: one Triton pass over ~8M rows.
    Keeps rows where ps_suppkey ∈ EU supplier set.
    Returns (partkey, suppkey, cost) tensors for kept rows.
    """
    n = ps_partkey.numel()
    max_suppkey = int(eu_suppkey_bitmap.numel() - 1)
    capacity = n  # upper bound on output size

    out_partkey = torch.empty(capacity, dtype=torch.int64, device=ps_partkey.device)
    out_suppkey = torch.empty(capacity, dtype=torch.int64, device=ps_suppkey.device)
    out_cost    = torch.empty(capacity, dtype=torch.float64, device=ps_supplycost.device)
    out_count   = torch.zeros(1, dtype=torch.int64, device=ps_partkey.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._filter_partsupp_kernel[grid](
        ps_partkey, ps_suppkey, ps_supplycost,
        eu_suppkey_bitmap, max_suppkey,
        out_partkey, out_suppkey, out_cost,
        out_count, capacity, n,
    )
    k = int(out_count.item())
    return out_partkey[:k], out_suppkey[:k], out_cost[:k]


# ---------------------------------------------------------------------------
# Helper: build EU supplier bitmap on GPU
# ---------------------------------------------------------------------------
def _build_suppkey_bitmap(eu_suppkeys: torch.Tensor) -> torch.Tensor:
    """Build a uint8 bitmap of shape [max_suppkey+1] where 1 = in EU."""
    max_key = int(eu_suppkeys.max().item()) + 1
    bitmap = torch.zeros(max_key, dtype=torch.uint8, device=eu_suppkeys.device)
    bitmap[eu_suppkeys] = 1
    return bitmap


# ---------------------------------------------------------------------------
# Main query function
# ---------------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment
        FROM part, supplier, partsupp, nation, region
        WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 15
          AND p_type LIKE '%BRASS' AND s_nationkey = n_nationkey
          AND n_regionkey = r_regionkey AND r_name = 'EUROPE'
          AND ps_supplycost = (SELECT min(ps_supplycost) FROM partsupp, supplier, nation, region
                               WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
                                 AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
                                 AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;

    Description:
        TPC-H Q2. Finds the cheapest European supplier for each qualifying part
        (size=15, p_type ending in BRASS).

        Hot path optimisation:
        - cuDF handles string/join ops on small dimension tables (region, nation, supplier).
        - A **fused Triton kernel** (_filter_partsupp_kernel) makes a single pass over the
          ~8M partsupp rows, writing only EU-relevant rows into a compact output buffer.
          This avoids a Python-level isin() + materialisation of a large intermediate.
        - The min-cost subquery and final joins run on the compact filtered partsupp frame
          (much smaller than full 8M), reducing subsequent cuDF work.
        - Memory-bound: one HBM read pass over 3 int64/float64 columns (~192 MB) fused
          with bitmap lookup, saving a separate materialisation step.

    Params:
        size_val (int): part size filter (default 15).
        type_suffix (str): suffix for p_type LIKE match (default 'BRASS').
        region_name (str): region filter literal (default 'EUROPE').
        limit (int): number of rows to return (default 100).
    """
    df_part     = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation   = tables["nation"]
    df_region   = tables["region"]

    # ------------------------------------------------------------------
    # Step 1: EU region key (tiny table, CPU-friendly)
    # ------------------------------------------------------------------
    eu_region_keys = df_region.loc[
        df_region["r_name"] == region_name, "r_regionkey"
    ].to_arrow().to_pylist()

    # ------------------------------------------------------------------
    # Step 2: EU nations
    # ------------------------------------------------------------------
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)][
        ["n_nationkey", "n_name"]
    ].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step 3: EU suppliers + attach n_name
    # ------------------------------------------------------------------
    eu_nation_keys = nation_eu["n_nationkey"].to_arrow().to_pylist()
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)][
        ["s_suppkey", "s_name", "s_address", "s_phone", "s_acctbal", "s_comment", "s_nationkey"]
    ].reset_index(drop=True)

    supp_eu_named = supp_eu.merge(
        nation_eu, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)
    # columns: s_suppkey, s_name, s_address, s_phone, s_acctbal, s_comment, s_nationkey, n_name

    # ------------------------------------------------------------------
    # Step 4: Fused Triton filter of partsupp → EU-suppkey rows only
    # ------------------------------------------------------------------
    # Build GPU tensors for partsupp
    ps_partkey_t   = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(),    dtype=torch.int64)
    ps_suppkey_t   = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(),    dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64)

    # EU suppkey bitmap
    eu_suppkeys_t = torch.as_tensor(supp_eu["s_suppkey"].to_cupy(), dtype=torch.int64)
    bitmap = _build_suppkey_bitmap(eu_suppkeys_t)

    # Single fused pass over 8M partsupp rows
    filt_partkey, filt_suppkey, filt_cost = _launch_filter_partsupp(
        ps_partkey_t, ps_suppkey_t, ps_supplycost_t, bitmap
    )

    # Build compact cuDF frame from filtered tensors
    import cupy as cp
    ps_eu = cudf.DataFrame({
        "ps_partkey":    cudf.Series(cp.asarray(filt_partkey)),
        "ps_suppkey":    cudf.Series(cp.asarray(filt_suppkey)),
        "ps_supplycost": cudf.Series(cp.asarray(filt_cost)),
    })

    # ------------------------------------------------------------------
    # Step 5: Min supply cost per partkey (EU suppliers only)
    # ------------------------------------------------------------------
    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost.columns = ["ps_partkey", "min_supplycost"]

    # ------------------------------------------------------------------
    # Step 6: Filter parts by size and type suffix
    # ------------------------------------------------------------------
    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)][
        ["p_partkey", "p_mfgr"]
    ].reset_index(drop=True)

    # Join parts with min_cost
    parts_min = parts_f.merge(
        min_cost, left_on="p_partkey", right_on="ps_partkey", how="inner"
    ).reset_index(drop=True)
    # columns: p_partkey, p_mfgr, ps_partkey, min_supplycost

    # ------------------------------------------------------------------
    # Step 7: Join ps_eu with parts_min → filter ps_supplycost == min
    # ------------------------------------------------------------------
    cand = ps_eu.merge(parts_min, on="ps_partkey", how="inner").reset_index(drop=True)
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]][
        ["ps_suppkey", "p_partkey", "p_mfgr"]
    ].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step 8: Join with EU suppliers (includes n_name)
    # ------------------------------------------------------------------
    result = cand.merge(
        supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step 9: Project, sort, limit
    # ------------------------------------------------------------------
    final = result[
        ["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr",
         "s_address", "s_phone", "s_comment"]
    ].copy()

    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return final.iloc[:limit].reset_index(drop=True)
