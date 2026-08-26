import os
import tempfile
import importlib.util
import linecache
import types
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _scatter_i32_kernel(
    key_ptr,
    val_ptr,
    out_ptr,
    n_elements,
    out_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    keys = tl.load(key_ptr + offs, mask=mask, other=-1)
    vals = tl.load(val_ptr + offs, mask=mask, other=-1)
    keep = mask & (keys >= 0) & (keys < out_size)

    tl.store(out_ptr + keys, vals.to(tl.int32), mask=keep)


@triton.jit
def _mark_u8_kernel(
    key_ptr,
    out_ptr,
    n_elements,
    out_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    keys = tl.load(key_ptr + offs, mask=mask, other=-1)
    keep = mask & (keys >= 0) & (keys < out_size)
    one = tl.full((BLOCK_SIZE,), 1, tl.uint8)

    tl.store(out_ptr + keys, one, mask=keep)


@triton.jit
def _build_supplier_bitset_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    part_gid_ptr,
    bad_supp_ptr,
    bitset_ptr,
    n_elements,
    part_map_size,
    supp_map_size,
    n_words,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pkeys = tl.load(ps_partkey_ptr + offs, mask=mask, other=-1)
    supps = tl.load(ps_suppkey_ptr + offs, mask=mask, other=-1)

    part_ok = mask & (pkeys >= 0) & (pkeys < part_map_size)
    supp_ok = mask & (supps >= 0) & (supps < supp_map_size)

    gids = tl.load(part_gid_ptr + pkeys, mask=part_ok, other=-1)
    bad = tl.load(bad_supp_ptr + supps, mask=supp_ok, other=1)

    keep = part_ok & supp_ok & (gids >= 0) & (bad == 0)

    word = (supps >> 5).to(tl.int64)
    bitpos = (supps & 31).to(tl.uint32)
    bit = tl.full((BLOCK_SIZE,), 1, tl.uint32) << bitpos
    bitset_idx = gids.to(tl.int64) * n_words + word

    tl.atomic_or(bitset_ptr + bitset_idx, bit, sem="relaxed", mask=keep)


@triton.jit
def _count_bitset_kernel(
    bitset_ptr,
    counts_ptr,
    n_words,
    BLOCK_WORDS: tl.constexpr,
):
    gid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_WORDS)
    mask = offs < n_words

    words = tl.load(bitset_ptr + gid * n_words + offs, mask=mask, other=0).to(tl.uint32)

    pcs = tl.full((BLOCK_WORDS,), 0, tl.int64)
    w = words
    for _ in tl.static_range(0, 32):
        pcs += (w & 1).to(tl.int64)
        w = w >> 1

    total = tl.sum(pcs, axis=0)
    tl.store(counts_ptr + gid, total)
'''


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q16_triton_")
    path = os.path.join(tmpdir, "_q16_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q16_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Could not create import spec for Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result() -> cudf.DataFrame:
    """Return the reference-compatible empty Q16 result on cuDF."""
    return cudf.DataFrame(
        {
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        }
    )


def _series_to_i64_tensor(series: cudf.Series) -> torch.Tensor:
    """Convert a cuDF integer Series to a CUDA torch int64 tensor without moving through CPU."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int64)


def _launch_scatter_i32(
    keys: torch.Tensor,
    vals: torch.Tensor,
    out: torch.Tensor,
    block_size: int = 256,
) -> None:
    """
    Fill a dense int32 map on GPU with a Triton scatter.

    This runs on the GPU and avoids a cuDF join against partsupp: filtered part keys are
    materialized once as partkey -> group-id, then the large partsupp scan can do O(1)
    lookups in the fused Triton kernel.
    """
    n = int(keys.numel())
    if n == 0:
        return
    grid = (triton.cdiv(n, block_size),)
    _K._scatter_i32_kernel[grid](keys, vals, out, n, int(out.numel()), BLOCK_SIZE=block_size)


def _launch_mark_u8(
    keys: torch.Tensor,
    out: torch.Tensor,
    block_size: int = 256,
) -> None:
    """
    Mark bad supplier keys in a dense uint8 GPU map using Triton.

    The resulting lookup table is read by the fused partsupp scan so the anti-join against
    bad suppliers does not require materializing an 8M-row cuDF filtered table.
    """
    n = int(keys.numel())
    if n == 0:
        return
    grid = (triton.cdiv(n, block_size),)
    _K._mark_u8_kernel[grid](keys, out, n, int(out.numel()), BLOCK_SIZE=block_size)


def _query_core(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    part_gid_by_key: torch.Tensor,
    bad_supp_by_key: torch.Tensor,
    num_groups: int,
    max_suppkey: int,
    block_size: int = 512,
) -> torch.Tensor:
    """
    Count distinct suppliers per group using fused Triton GPU kernels.

    GPU work:
      1. One fused scan over partsupp performs the part-key lookup, bad-supplier lookup,
         filtering, and projection into a dense per-group supplier bitset.
      2. A second Triton kernel counts set bits in each group's bitset into int64 counts.

    This replaces the reference's materialized cuDF anti-join + join + torch.unique over
    pair rows. The hot path is memory-bound; dense lookups and bitset atomics reduce large
    temporary HBM traffic and avoid a sort/unique over millions of pairs.
    """
    if num_groups <= 0:
        return torch.empty((0,), dtype=torch.int64, device=ps_partkey.device)

    n_words = (int(max_suppkey) >> 5) + 1
    bitset = torch.empty((int(num_groups) * n_words,), dtype=torch.uint32, device=ps_partkey.device)
    bitset.zero_()

    n = int(ps_partkey.numel())
    if n > 0:
        grid = (triton.cdiv(n, block_size),)
        _K._build_supplier_bitset_kernel[grid](
            ps_partkey,
            ps_suppkey,
            part_gid_by_key,
            bad_supp_by_key,
            bitset,
            n,
            int(part_gid_by_key.numel()),
            int(bad_supp_by_key.numel()),
            n_words,
            BLOCK_SIZE=block_size,
        )

    counts = torch.empty((int(num_groups),), dtype=torch.int64, device=ps_partkey.device)
    block_words = int(triton.next_power_of_2(n_words))
    grid_count = (int(num_groups),)
    _K._count_bitset_kernel[grid_count](
        bitset,
        counts,
        n_words,
        BLOCK_WORDS=block_words,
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
        TPC-H Q16. cuDF handles string predicates and small dimension preparation:
        filtering part by brand/type/size, finding bad suppliers by comment regex, and
        assigning group ids for (p_brand, p_type, p_size). The large partsupp hot path
        runs in Triton: a fused GPU scan performs the part join lookup, bad-supplier
        anti-join lookup, and distinct-supplier projection into a dense bitset, followed
        by a Triton bit-count reduction. This is faster than materializing the full join
        and using torch.unique because it minimizes temporary HBM traffic and avoids a
        sort/unique over millions of (group, supplier) pairs.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables containing part, partsupp,
            and supplier.
        excluded_brand (str): Brand to exclude.
        excluded_type_prefix (str): Type prefix to exclude, matching SQL NOT LIKE
            'prefix%'.
        sizes (tuple[int, ...]): Allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern used by the supplier
            subquery; it is converted to the same regex form as the reference.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    if len(part_filtered) == 0 or len(df_partsupp) == 0:
        return _empty_result()

    group_df = part_filtered[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    if len(group_df) == 0:
        return _empty_result()

    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    part_with_gid = part_filtered.merge(group_df, on=["p_brand", "p_type", "p_size"])[
        ["p_partkey", "_gid"]
    ]

    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(bad_supplier_comment_pattern.replace("%", ".*"))
    ]["s_suppkey"]

    max_partkey = int(max(int(df_part["p_partkey"].max()), int(df_partsupp["ps_partkey"].max())))
    max_suppkey = int(max(int(df_supplier["s_suppkey"].max()), int(df_partsupp["ps_suppkey"].max())))

    part_keys_t = _series_to_i64_tensor(part_with_gid["p_partkey"])
    part_gids_t = _series_to_i64_tensor(part_with_gid["_gid"])
    ps_partkey_t = _series_to_i64_tensor(df_partsupp["ps_partkey"])
    ps_suppkey_t = _series_to_i64_tensor(df_partsupp["ps_suppkey"])

    device = ps_partkey_t.device

    part_gid_by_key = torch.full((max_partkey + 1,), -1, dtype=torch.int32, device=device)
    _launch_scatter_i32(part_keys_t, part_gids_t, part_gid_by_key)

    bad_supp_by_key = torch.zeros((max_suppkey + 1,), dtype=torch.uint8, device=device)
    if len(bad_suppliers) > 0:
        bad_supp_t = _series_to_i64_tensor(bad_suppliers)
        _launch_mark_u8(bad_supp_t, bad_supp_by_key)

    counts_t = _query_core(
        ps_partkey=ps_partkey_t,
        ps_suppkey=ps_suppkey_t,
        part_gid_by_key=part_gid_by_key,
        bad_supp_by_key=bad_supp_by_key,
        num_groups=len(group_df),
        max_suppkey=max_suppkey,
    )

    result = cudf.DataFrame(
        {
            "p_brand": group_df["p_brand"],
            "p_type": group_df["p_type"],
            "p_size": group_df["p_size"],
            "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
        }
    )

    result = result[result["supplier_cnt"] > 0]
    if len(result) == 0:
        return _empty_result()

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
