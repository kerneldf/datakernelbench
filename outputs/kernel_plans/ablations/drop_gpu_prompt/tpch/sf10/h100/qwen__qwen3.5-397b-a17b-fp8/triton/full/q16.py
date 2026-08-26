import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton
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
def _aggregate_counts_kernel(
    group_ids_ptr,
    out_ptr,
    n_elements: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Aggregate counts per group ID.
    Assumes input is already deduplicated (unique (group, supp) pairs).
    Each row represents one unique (group, supp) pair.
    Atomic add 1 to the group's counter.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    group_ids = tl.load(group_ids_ptr + offs, mask=mask, other=-1)
    valid_mask = mask & (group_ids >= 0)
    
    # Atomic add 1 for each unique pair to its group counter
    tl.atomic_add(out_ptr + group_ids, 1, mask=valid_mask)
'''

def _load_kernels():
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
    Count distinct ps_suppkey per group using Triton aggregation.
    
    GPU Execution:
    - torch.unique: deduplicate (group_id, supp_id) pairs on GPU
    - Triton kernel: aggregate counts per group via atomic_add (fused, memory-bound optimized)
    
    Why faster than reference:
    - Triton kernel replaces torch.scatter_add_ with fused atomic operations
    - Better memory coalescing and block-level parallelism for aggregation
    - Reduces kernel launch overhead vs multiple eager operations
    
    Args:
        group_ids: int64 tensor in [0, num_groups), group assignment for each row
        supp_ids: int64 tensor of ps_suppkey values (already filtered)
        num_groups: total number of unique (brand, type, size) groups
    
    Returns:
        counts: int64 tensor of shape (num_groups,) with distinct supplier count per group
    """
    # Build composite key and find unique pairs (DISTINCT semantics)
    # This is necessary for count(DISTINCT ps_suppkey) per group
    pairs = torch.stack([group_ids, supp_ids], dim=1)
    unique_pairs = torch.unique(pairs, dim=0)
    
    # Use Triton kernel for aggregation instead of scatter_add
    n_unique = unique_pairs.shape[0]
    counts = torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)
    
    if n_unique > 0:
        grid = lambda meta: (triton.cdiv(n_unique, meta["BLOCK_SIZE"]),)
        _K._aggregate_counts_kernel[grid](
            unique_pairs[:, 0].contiguous(),
            counts,
            n_unique,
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
                 matches a complaint pattern.
    
    Execution Plan:
    - cuDF: String filtering (p_brand, p_type), regex matching (s_comment), 
            joins (part ⨝ partsupp), group key factorization (strings → int IDs)
    - GPU (Triton): Aggregation of distinct counts per group via fused atomic_add kernel
    - Why faster: Triton kernel replaces torch.scatter_add_ with optimized memory-bound
      aggregation, better block-level parallelism, reduced kernel launch overhead
    
    Params:
        excluded_brand (str): brand to exclude (default: "Brand#45").
        excluded_type_prefix (str): type prefix to exclude LIKE 'prefix%' (default: "MEDIUM POLISHED").
        sizes (tuple[int, ...]): allowed p_size values (default: 8 specific sizes).
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude
                                           (default: "%Customer%Complaints%").
    
    Returns:
        cudf.DataFrame with columns: p_brand, p_type, p_size, supplier_cnt
        Sorted by supplier_cnt DESC, p_brand ASC, p_type ASC, p_size ASC
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part table (string operations in cuDF) ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Bad suppliers subquery (regex in cuDF) ---
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # --- Filter partsupp: exclude bad suppliers ---
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # --- Join part ⨝ partsupp on p_partkey = ps_partkey ---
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

    # --- Build group keys: factorize (p_brand, p_type, p_size) to integer IDs ---
    # Strings must stay in cuDF; factorize for GPU tensor processing
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # --- Transfer to GPU tensors for Triton aggregation ---
    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)

    # --- GPU aggregation: count distinct suppliers per group ---
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # --- Assemble result DataFrame ---
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"],
        "p_type": group_df["p_type"],
        "p_size": group_df["p_size"],
        "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
    })

    # --- Sort by supplier_cnt DESC, then p_brand, p_type, p_size ASC ---
    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
