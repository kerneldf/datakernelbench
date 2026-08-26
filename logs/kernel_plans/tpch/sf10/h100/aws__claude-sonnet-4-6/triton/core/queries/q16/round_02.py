import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
from typing import Tuple

# ---------------------------------------------------------------------------
# Triton kernel source — written to disk so @triton.jit compiles correctly.
#
# Hot path analysis (TPC-H Q16):
#   After cuDF joins/filters we have 1D tensors: group_ids, supp_ids.
#   Task: count distinct supp_ids per group_id.
#   Memory-bound: pack pairs → unique → scatter count.
#
# Optimization over reference:
#   1. _pack_pairs_kernel: fused single pass over two columns → one int64 key
#      (avoids torch.stack which allocates an (N,2) intermediate).
#   2. torch.unique on packed int64 scalars (fast CUB sort).
#   3. _scatter_count_kernel: one lane per unique pair, atomic add 1.
#      Correctly: each lane does exactly one tl.atomic_add(counts_ptr + gid, 1)
#      gated by the bounds mask — no vector atomic_add bug.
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
)
@triton.jit
def _pack_pairs_kernel(
    group_ids_ptr,    # int64 ptr: input group ids
    supp_ids_ptr,     # int64 ptr: input supp ids
    packed_ptr,       # int64 ptr: output packed keys
    n_elements,       # int: total number of rows
    max_supp_plus1,   # int64 scalar: multiplier for packing
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused pass: pack (group_id, supp_id) -> int64 key = group_id * max_supp_plus1 + supp_id.
    One pass over both columns, avoids torch.stack intermediate (N,2) tensor.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    gid = tl.load(group_ids_ptr + offs, mask=mask, other=0)
    sid = tl.load(supp_ids_ptr + offs, mask=mask, other=0)
    packed = gid * max_supp_plus1 + sid
    tl.store(packed_ptr + offs, packed, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_unique"],
)
@triton.jit
def _scatter_count_kernel(
    unique_gids_ptr,  # int64 ptr: group id for each unique (group, supp) pair
    counts_ptr,       # int64 ptr: output counts[num_groups], pre-zeroed
    n_unique,         # int: number of unique pairs
    BLOCK_SIZE: tl.constexpr,
):
    """
    For each unique (group_id, supp_id) pair, increment counts[group_id] by 1.
    Each lane does exactly one scalar atomic_add(counts_ptr + lane_gid, 1).
    Memory-bound: one load + one atomic per element.

    Correctness: tl.atomic_add with a scalar pointer offset per lane is correct.
    The key insight: we pass the scalar address counts_ptr + gid[i] per lane,
    NOT a vector — Triton handles this as per-lane scalar atomics.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_unique
    gid = tl.load(unique_gids_ptr + offs, mask=mask, other=0)
    # Per-lane scalar atomic add: each active lane increments its group by 1.
    # Use mask to ensure OOB lanes don't write.
    tl.atomic_add(counts_ptr + gid, 1, mask=mask)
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


def _launch_pack_pairs(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    max_supp_plus1: int,
) -> torch.Tensor:
    """
    GPU: fused Triton kernel packs two int64 columns into one int64 key per row.
    Avoids torch.stack which materialises an (N, 2) intermediate tensor.
    """
    n = group_ids.numel()
    packed = torch.empty(n, dtype=torch.int64, device=group_ids.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._pack_pairs_kernel[grid](
        group_ids,
        supp_ids,
        packed,
        n,
        max_supp_plus1,
    )
    return packed


def _launch_scatter_count(
    unique_group_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    GPU: fused Triton scatter-count.
    Each lane does atomic_add(counts[gid], 1) for its unique pair's group.
    Replaces eager: zeros(num_groups) + ones(n_unique) + scatter_add_.
    """
    n_unique = unique_group_ids.numel()
    counts = torch.zeros(num_groups, dtype=torch.int64, device=unique_group_ids.device)
    if n_unique == 0:
        return counts
    grid = lambda meta: (triton.cdiv(n_unique, meta["BLOCK_SIZE"]),)
    _K._scatter_count_kernel[grid](
        unique_group_ids,
        counts,
        n_unique,
    )
    return counts


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group using fused Triton kernels.

    What runs where:
    - GPU Triton (_pack_pairs_kernel): fuse two column loads into one packed
      int64 key per row — avoids torch.stack's (N,2) intermediate tensor.
    - GPU PyTorch (torch.unique): fast CUB-based sort+unique on int64 scalars.
    - GPU Triton (_scatter_count_kernel): scatter count — each lane does one
      atomic_add(counts[gid], 1), correctly gated by a bounds mask.

    Why faster than reference:
    - One Triton pass replaces torch.stack (allocs N*2*8 bytes intermediate).
    - scatter_count kernel avoids allocating a temporary 'ones' tensor and
      the separate scatter_add_ kernel launch.
    - Fewer HBM bytes: pack reduces 2 column reads to 1 output vs stack's 2.

    group_ids: int64 tensor in [0, num_groups)
    supp_ids: int64 tensor of ps_suppkey values (already filtered).
    """
    if group_ids.numel() == 0:
        return torch.zeros(num_groups, dtype=torch.int64, device=group_ids.device)

    # Compute max supp_id for safe packing
    max_supp = int(supp_ids.max().item())
    max_supp_plus1 = max_supp + 1

    # Fused Triton pass: pack (group_id, supp_id) → single int64 key
    packed = _launch_pack_pairs(group_ids, supp_ids, max_supp_plus1)

    # Deduplicate packed keys on GPU (torch.unique uses CUB sort — well optimized)
    unique_packed = torch.unique(packed)

    # Recover group ids from unique packed keys
    unique_group_ids = unique_packed // max_supp_plus1

    # Fused Triton scatter-count: count unique pairs per group
    counts = _launch_scatter_count(unique_group_ids, num_groups)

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
    Params:
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude.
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

    # --- Build group keys on host/cuDF side (strings can't go to torch) ---
    # Factorize composite (p_brand, p_type, p_size) into integer group ids.
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    group_ids_t = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)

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
