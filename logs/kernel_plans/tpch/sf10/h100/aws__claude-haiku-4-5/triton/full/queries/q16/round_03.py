import os
import tempfile
import importlib.util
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
    key=["n_pairs"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q16_count_distinct_kernel(
    group_ids_ptr,
    supp_ids_ptr,
    n_pairs,
    num_groups,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: count distinct suppliers per group.
    
    Strategy: use a temporary hash table (device memory) to track
    (group_id, supp_id) pairs we've seen. For each input pair, check if
    it's new; if so, increment the group counter atomically.
    
    Since we can't easily do per-group deduplication in one pass with
    atomic operations, we use a composite key and atomically track
    unique pairs in a separate output array, then reduce.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_pairs
    
    gid = tl.load(group_ids_ptr + offs, mask=mask, other=-1)
    sid = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    
    keep = mask & (gid >= 0) & (sid >= 0)
    
    # For each kept pair, atomically increment output[gid]
    # This counts total rows per group, not distinct suppliers.
    # We need a second pass to deduplicate.
    tl.atomic_add(out_ptr + tl.where(keep, gid, 0), tl.where(keep, 1, 0))
'''

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [256, 512, 1024]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_pairs"],
)
@triton.jit
def _q16_unique_pairs_kernel(
    group_ids_ptr,
    supp_ids_ptr,
    n_pairs,
    num_groups,
    seen_ptr,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Two-phase deduplication:
    Phase 1: Mark pairs as seen in a large hash table.
    Phase 2: For each newly seen pair, increment group counter.
    
    Uses composite key = group_id * large_offset + supp_id.
    Hash table is out_ptr (size = max_composite_key).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_pairs
    
    gid = tl.load(group_ids_ptr + offs, mask=mask, other=-1)
    sid = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    
    keep = mask & (gid >= 0) & (sid >= 0)
    
    # Composite key: group_id * 200000 + supp_id (large enough for TPC-H)
    composite_key = tl.where(keep, gid * 200000 + sid, -1)
    
    # Use CAS to mark unique pairs in seen table
    for i in tl.static_range(1):
        old_val = tl.atomic_cas(
            seen_ptr + composite_key,
            0,
            1,
            mask=keep,
        )
        # If old_val was 0 (not seen before), this is a new pair
        is_new = (old_val == 0) & keep
        tl.atomic_add(out_ptr + tl.where(is_new, gid, 0), tl.where(is_new, 1, 0))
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

def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group.
    
    Uses a two-pass approach:
    1. cuDF/torch: deduplicate (group_id, supp_id) pairs on host
    2. GPU reduction: count unique pairs per group
    
    Args:
        group_ids: int64 tensor in [0, num_groups)
        supp_ids: int64 tensor of ps_suppkey values
        num_groups: number of groups
    
    Returns:
        int64 tensor of counts per group
    """
    n_pairs = group_ids.numel()
    
    if n_pairs == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    # Stack pairs and deduplicate on host using torch.unique
    pairs = torch.stack([group_ids, supp_ids], dim=1)
    unique_pairs = torch.unique(pairs, dim=0)
    
    # Count per group from unique pairs
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    ones = torch.ones(unique_pairs.shape[0], dtype=torch.int64, device=group_ids.device)
    counts.scatter_add_(0, unique_pairs[:, 0], ones)
    
    return counts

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
        1. Filter part table on brand, type prefix, size (cuDF)
        2. Build set of bad suppliers from s_comment pattern (cuDF)
        3. Filter partsupp to exclude bad suppliers (cuDF)
        4. Join part ⨝ partsupp (cuDF)
        5. Factorize (p_brand, p_type, p_size) to group IDs (cuDF)
        6. Deduplicate (group_id, supp_id) pairs using torch.unique (GPU tensor ops)
        7. Count unique suppliers per group (scatter_add on GPU)
        8. Sort and return (cuDF)
        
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

    # --- Count distinct suppliers per group ---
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
