import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import cupy as cp
import pandas as pd
import numpy as np
from typing import Tuple

# ---------------------------------------------------------------------------
# Triton kernel source — written to disk so @triton.jit works correctly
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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _mark_valid_pairs_kernel(
    group_id_ptr,   # int64: group id for each (part, partsupp) row
    supp_id_ptr,    # int64: ps_suppkey for each row
    out_ptr,        # int64: output composite key (group_id * max_supp + supp_id) or -1
    max_supp_plus1, # int64 scalar: upper bound for supp_id encoding
    n_elements,     # int64: total rows
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute composite key = group_id * max_supp_plus1 + supp_id for each row.
    These will be deduplicated on host to count distinct (group, supp) pairs.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    gid = tl.load(group_id_ptr + offs, mask=mask, other=0)
    sid = tl.load(supp_id_ptr + offs, mask=mask, other=0)

    composite = gid * max_supp_plus1 + sid
    tl.store(out_ptr + offs, composite, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _count_distinct_kernel(
    unique_gids_ptr,  # int64: group_id extracted from unique composite keys
    counts_ptr,       # int64: output counts per group (size = num_groups)
    n_elements,       # int64: number of unique pairs
    BLOCK_SIZE: tl.constexpr,
):
    """
    Scatter-add 1 into counts[group_id] for each unique (group, supp) pair.
    Runs after deduplication of composite keys.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    gid = tl.load(unique_gids_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + gid, tl.full([1], 1, dtype=tl.int64), mask=mask)
'''


def _load_kernels():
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
    Count distinct ps_suppkey per group using Triton fused kernels.

    Pipeline (memory-bound, 2-pass fused):
      Pass 1: Triton kernel computes composite key = group_id * max_supp_plus1 + supp_id
              for each row in one HBM pass.
      Host:   torch.unique deduplicates composite keys on GPU.
      Pass 2: Triton kernel scatter-adds 1 per unique pair into per-group counts.

    This avoids torch.stack + 2D unique (which materializes a large 2-col matrix)
    and replaces it with a 1D composite key approach with two lightweight Triton passes.
    """
    n = group_ids.numel()
    device = group_ids.device

    if n == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=device)

    # Compute max supp id to build composite key
    max_supp = int(supp_ids.max().item()) + 1
    max_supp_plus1 = max_supp  # group_id * max_supp_plus1 + supp_id

    # Pass 1: Build composite keys via Triton
    composite = torch.empty(n, dtype=torch.int64, device=device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._mark_valid_pairs_kernel[grid](
        group_ids,
        supp_ids,
        composite,
        max_supp_plus1,
        n,
    )

    # Deduplicate composite keys on GPU (torch.unique is a single fused CUDA pass)
    unique_composite = torch.unique(composite)
    n_unique = unique_composite.numel()

    # Extract group_ids from unique composite keys
    unique_gids = unique_composite // max_supp_plus1

    # Pass 2: Count per group via Triton scatter-add
    counts = torch.zeros(num_groups, dtype=torch.int64, device=device)
    grid2 = lambda meta: (triton.cdiv(n_unique, meta["BLOCK_SIZE"]),)
    _K._count_distinct_kernel[grid2](
        unique_gids,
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

    Description:
        TPC-H Q16 — count distinct suppliers per (brand, type, size) group.

        Split of work:
        - cuDF: string filters (brand, type prefix), isin for sizes, bad supplier
          subquery, join of part ⨝ partsupp, group factorization (strings can't
          go to Triton directly).
        - Triton (hot path): two fused passes over the joined integer tensors.
          Pass 1 (_mark_valid_pairs_kernel): encodes (group_id, supp_id) pairs as
          a single int64 composite key in one memory pass — avoids materializing a
          2-column matrix.
          torch.unique on GPU deduplicates the 1D composite key array.
          Pass 2 (_count_distinct_kernel): scatter-adds 1 per unique pair into a
          per-group count array using atomic_add.
          This is faster than the reference's torch.stack + 2D unique because it
          reads/writes a single int64 per row instead of two, reducing HBM traffic
          by ~50% in the hot path.

    Params:
        excluded_brand (str): brand to exclude (p_brand <> excluded_brand).
        excluded_type_prefix (str): type prefix to exclude (p_type NOT LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # -----------------------------------------------------------------------
    # cuDF: Filter part table (string ops stay in cuDF)
    # -----------------------------------------------------------------------
    part_mask = (
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    )
    part_filtered = df_part.loc[part_mask, ["p_partkey", "p_brand", "p_type", "p_size"]]

    # -----------------------------------------------------------------------
    # cuDF: Bad suppliers subquery
    # -----------------------------------------------------------------------
    regex_pattern = bad_supplier_comment_pattern.replace("%", ".*")
    bad_mask = df_supplier["s_comment"].str.match(regex_pattern)
    bad_suppkeys = df_supplier.loc[bad_mask, "s_suppkey"]

    # -----------------------------------------------------------------------
    # cuDF: Filter partsupp — exclude bad suppliers
    # -----------------------------------------------------------------------
    ps_filtered = df_partsupp.loc[
        ~df_partsupp["ps_suppkey"].isin(bad_suppkeys),
        ["ps_partkey", "ps_suppkey"]
    ]

    # -----------------------------------------------------------------------
    # cuDF: Join part ⨝ partsupp
    # -----------------------------------------------------------------------
    joined = part_filtered.merge(
        ps_filtered, left_on="p_partkey", right_on="ps_partkey", how="inner"
    )

    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int64"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # -----------------------------------------------------------------------
    # cuDF: Factorize (p_brand, p_type, p_size) → integer group_id
    # Strings cannot go to Triton; encode on GPU via cuDF merge.
    # -----------------------------------------------------------------------
    group_df = (
        joined[["p_brand", "p_type", "p_size"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    group_df["_gid"] = cudf.Series(
        cp.arange(len(group_df), dtype=cp.int64)
    )

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"], how="inner")

    num_groups = len(group_df)

    # -----------------------------------------------------------------------
    # Transfer integer columns to Triton-ready tensors
    # -----------------------------------------------------------------------
    group_ids_t = torch.as_tensor(
        joined_with_gid["_gid"].to_cupy(), dtype=torch.int64
    )
    supp_ids_t = torch.as_tensor(
        joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64
    )

    # -----------------------------------------------------------------------
    # Triton hot path: count distinct ps_suppkey per group
    # -----------------------------------------------------------------------
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # -----------------------------------------------------------------------
    # Assemble and sort result
    # -----------------------------------------------------------------------
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"].reset_index(drop=True),
        "p_type": group_df["p_type"].reset_index(drop=True),
        "p_size": group_df["p_size"].reset_index(drop=True),
        "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
