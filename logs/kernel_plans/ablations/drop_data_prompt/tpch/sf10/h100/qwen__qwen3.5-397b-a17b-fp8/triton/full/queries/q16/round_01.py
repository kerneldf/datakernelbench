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
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _distinct_count_kernel(
    group_ptr, supp_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Count distinct (group_id, supp_id) pairs per group.
    Assumes input is sorted by (group_id, supp_id).
    Each block processes a chunk, detects transitions, atomically increments group counts.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load current group and supp
    group = tl.load(group_ptr + offs, mask=mask, other=-1)
    supp = tl.load(supp_ptr + offs, mask=mask, other=-1)
    
    # Load previous element (for transition detection)
    prev_offs = offs - 1
    prev_valid = (prev_offs >= 0) & (prev_offs < n_elements)
    prev_group = tl.load(group_ptr + prev_offs, mask=prev_valid, other=-1)
    prev_supp = tl.load(supp_ptr + prev_offs, mask=prev_valid, other=-1)
    
    # Detect if this is a new (group, supp) pair
    # First element OR different from previous
    is_first_elem = (offs == 0)
    group_changed = (group != prev_group)
    supp_changed = (supp != prev_supp)
    is_new_pair = is_first_elem | group_changed | supp_changed
    is_new_pair = is_new_pair & mask
    
    # Atomically increment count for this group
    tl.atomic_add(out_ptr + group, is_new_pair.to(tl.int64))
'''

def _load_kernels():
    """
    Load Triton kernels from a temporary file.
    Required because @triton.jit needs on-disk source for compilation.
    """
    tmpdir = tempfile.mkdtemp(prefix="q16_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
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
    Count distinct ps_suppkey per group using Triton.
    
    cuDF handles: string filtering, joins, factorization, sorting.
    Triton handles: fused distinct count aggregation (one kernel pass vs. 
    torch.unique + scatter_add_ in reference).
    
    Assumes input is sorted by (group_id, supp_id) for correct distinct counting.
    
    Args:
        group_ids: int64 tensor in [0, num_groups), sorted with supp_ids
        supp_ids: int64 tensor of ps_suppkey values (already filtered), sorted
        num_groups: number of unique (brand, type, size) groups
    
    Returns:
        counts: int64 tensor of distinct supplier counts per group
    """
    n = group_ids.numel()
    if n == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    # Allocate output
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    # Launch Triton kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._distinct_count_kernel[grid](
        group_ids, supp_ids, counts, n,
    )
    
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
    
    Description: TPC-H Q16 — count distinct suppliers per (brand, type, size) with
                 filters on part attributes and excluding suppliers whose comment
                 matches a complaint pattern. Uses cuDF for string filtering/joins
                 (strings are inefficient in Triton) and Triton for the distinct 
                 count aggregation. The Triton kernel fuses the unique detection 
                 and counting into one pass over sorted data, reducing HBM traffic 
                 vs. the reference's torch.unique + scatter_add_ (two passes).
    
    Params:
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude.
    
    Returns:
        cudf.DataFrame with columns: p_brand, p_type, p_size, supplier_cnt
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table (cuDF optimized for string ops) ---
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

    # --- Join part ⨝ partsupp (cuDF merge is optimized) ---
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

    # --- Build group keys (factorize brand/type/size to integer IDs) ---
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    # --- Sort by (group_id, suppkey) for Triton distinct count kernel ---
    # Sorting ensures consecutive (group, supp) pairs are adjacent for transition detection
    joined_with_gid = joined_with_gid.sort_values(["_gid", "ps_suppkey"]).reset_index(drop=True)

    num_groups = len(group_df)

    # --- Convert to GPU tensors for Triton ---
    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)

    # --- Triton kernel: count distinct (group, supp) pairs per group ---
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
