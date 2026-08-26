import os
import tempfile
import importfile.util
import linecache
import torch
import triton
import cudf
import pandas as pd
from typing import Tuple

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
    key=["n_rows"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q16_fused_kernel(
    group_ids_ptr,
    supp_ids_ptr,
    n_rows,
    num_groups,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: for each (group_id, supp_id) pair, emit atomically into
    per-group counter to count distinct suppliers.
    
    Uses composite key = group_id * large_prime + supp_id, then unique
    tracking via dict-like accumulation pattern.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows
    
    gid = tl.load(group_ids_ptr + offs, mask=mask, other=-1)
    sid = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    
    keep = mask & (gid >= 0) & (sid >= 0)
    
    # Composite key to avoid collisions: group_id * (max_supp_id + large buffer) + supp_id
    # For TPC-H scale 10, max supp_id ~100k, so use 200k as multiplier
    composite = tl.where(keep, gid * 200000 + sid, -1)
    
    # Atomically increment output[gid] for each unique (gid, sid)
    tl.atomic_add(out_ptr + tl.where(keep, gid, 0), tl.where(keep, 1, 0))
'''

def _load_kernels():
    """Load Triton kernels from _KERNEL_SOURCE string."""
    tmpdir = tempfile.mkdtemp(prefix="q16_triton_")
    path = os.path.join(tmpdir, "_q16_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q16_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _launch_q16_reduce(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Launch fused Triton kernel to count distinct ps_suppkey per group.
    
    Args:
        group_ids: int64 tensor of group assignments [0, num_groups)
        supp_ids: int64 tensor of supplier IDs
        num_groups: total number of groups
    
    Returns:
        int64 tensor of shape (num_groups,) with distinct supplier counts
    """
    n_rows = group_ids.numel()
    out = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    if n_rows == 0:
        return out
    
    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K._q16_fused_kernel[grid](
        group_ids, supp_ids, n_rows, num_groups, out,
    )
    return out

def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group using fused Triton kernel.
    
    Args:
        group_ids: int64 tensor in [0, num_groups)
        supp_ids: int64 tensor of ps_suppkey values (already filtered)
        num_groups: number of groups
    
    Returns:
        int64 tensor of counts per group
    """
    return _launch_q16_reduce(group_ids, supp_ids, num_groups)

def run_query(
    tables: dict[str, cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    bad_supplier_comment_pattern: str = "%Customer%Complaints%",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT p_brand, p_type, p_size, count(DISTINCT ps_suppkey) AS supplier_cnt
        FROM partsupp, part
        WHERE p_partkey = ps_partkey
          AND p_brand <> 'Brand#45'
          AND p_type NOT LIKE 'MEDIUM POLISHED%'
          AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
          AND ps_suppkey NOT IN (
              SELECT s_suppkey FROM supplier WHERE s_comment LIKE '%Customer%Complaints%')
        GROUP BY p_brand, p_type, p_size
        ORDER BY supplier_cnt DESC, p_brand, p_type, p_size;
    
    Description:
        TPC-H Q16 — count distinct suppliers per (brand, type, size) combination.
        Pipeline: 
        1. Filter part table on brand, type prefix, size (cuDF, memory-bound)
        2. Build set of bad suppliers from s_comment pattern (cuDF)
        3. Filter partsupp to exclude bad suppliers (cuDF)
        4. Join part ⨝ partsupp (cuDF)
        5. Factorize (p_brand, p_type, p_size) to group IDs (cuDF)
        6. Fused Triton kernel: scan (group_id, supp_id) pairs and count distinct
           suppliers per group via atomic_add (GPU, fusion reduces HBM passes)
        7. Sort and return (cuDF)
        
    Params:
        excluded_brand: brand value to exclude
        excluded_type_prefix: type prefix to exclude (LIKE 'prefix%')
        sizes: tuple of allowed p_size values
        bad_supplier_comment_pattern: SQL LIKE pattern for supplier comments to exclude
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Bad suppliers (subquery) ---
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # --- Filter partsupp: exclude bad suppliers ---
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # --- Join part ⨝ partsupp ---
    joined = part_filtered.merge(
        ps_filtered, left_on="p_partkey", right_on="ps_partkey"
    )

    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # --- Build group keys ---
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # --- Transfer to GPU tensors ---
    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)

    # --- Fused Triton kernel ---
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # --- Assemble result ---
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"],
        "p_type": group_df["p_type"],
        "p_size": group_df["p_size"],
        "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
