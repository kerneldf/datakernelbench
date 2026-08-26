from __future__ import annotations

import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _count_distinct_sorted_pairs_kernel(
    gid_ptr,
    supp_ptr,
    counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    gid = tl.load(gid_ptr + offs, mask=mask, other=0)
    supp = tl.load(supp_ptr + offs, mask=mask, other=0)

    has_prev = offs > 0
    prev_gid = tl.load(gid_ptr + offs - 1, mask=mask & has_prev, other=-1)
    prev_supp = tl.load(supp_ptr + offs - 1, mask=mask & has_prev, other=-1)

    is_new_pair = (offs == 0) | (gid != prev_gid) | (supp != prev_supp)
    keep = mask & is_new_pair

    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    tl.atomic_add(counts_ptr + gid, one, sem="relaxed", mask=keep)
'''


def _load_kernels() -> ModuleType:
    """Write Triton JIT kernels to a real temporary Python file and import them from disk."""
    tmpdir = tempfile.mkdtemp(prefix="q16_triton_")
    path = os.path.join(tmpdir, "_q16_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q16_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result() -> cudf.DataFrame:
    """Create the exact empty cuDF result schema used by the reference query."""
    return cudf.DataFrame(
        {
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        }
    )


def _query_core(
    sorted_group_ids: torch.Tensor,
    sorted_supp_ids: torch.Tensor,
    num_groups: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Count distinct suppliers per group on the GPU with Triton.

    Inputs must already be sorted lexicographically by (group_id, supp_id).  The Triton
    kernel performs one coalesced pass over those sorted integer keys, detects boundaries
    between adjacent unique pairs in registers, and atomically increments one int64 count
    per group.  This avoids the reference PyTorch hot path's stack + torch.unique +
    scatter temporaries after cuDF has handled strings, joins, and sorting.
    """
    counts = torch.zeros(num_groups, dtype=torch.int64, device=sorted_group_ids.device)
    n_elements = int(sorted_group_ids.numel())
    if n_elements == 0 or num_groups == 0:
        return counts

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._count_distinct_sorted_pairs_kernel[grid](
        sorted_group_ids,
        sorted_supp_ids,
        counts,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=4,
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
              SELECT s_suppkey FROM supplier
              WHERE s_comment LIKE '%Customer%Complaints%')
        GROUP BY p_brand, p_type, p_size
        ORDER BY supplier_cnt DESC, p_brand, p_type, p_size;

    Description:
        TPC-H Q16.  cuDF performs the string predicates, bad-supplier subquery,
        hash joins, and lexicographic sort of integer pair keys because those operations
        involve strings and variable-cardinality relations.  The distinct-count hot path
        then runs in one fused Triton GPU pass over sorted (_gid, ps_suppkey) pairs:
        adjacent duplicate pairs are skipped in registers and int64 group counts are
        updated directly.  Compared with the reference PyTorch core, this removes the
        torch.stack, torch.unique(dim=0), ones allocation, and scatter_add sequence.

    Params:
        tables: Input cuDF tables containing "part", "partsupp", and "supplier".
        excluded_brand: p_brand value to exclude.
        excluded_type_prefix: prefix for p_type values to exclude.
        sizes: allowed p_size values.
        bad_supplier_comment_pattern: SQL LIKE-style pattern used by the reference
            implementation after replacing '%' with '.*' for regex matching.

    Returns:
        cuDF DataFrame with columns p_brand, p_type, p_size, supplier_cnt.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    part_mask = (
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    )
    part_filtered = df_part.loc[
        part_mask, ["p_partkey", "p_brand", "p_type", "p_size"]
    ]

    if len(part_filtered) == 0:
        return _empty_result()

    bad_regex = bad_supplier_comment_pattern.replace("%", ".*")
    bad_suppliers = df_supplier.loc[
        df_supplier["s_comment"].str.match(bad_regex), "s_suppkey"
    ]

    ps_filtered = df_partsupp.loc[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers),
        ["ps_partkey", "ps_suppkey"],
    ]

    if len(ps_filtered) == 0:
        return _empty_result()

    group_df = (
        part_filtered[["p_brand", "p_type", "p_size"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    num_groups = len(group_df)
    if num_groups == 0:
        return _empty_result()

    group_df["_gid"] = cudf.Series(range(num_groups), dtype="int64")

    part_gid = part_filtered.merge(
        group_df, on=["p_brand", "p_type", "p_size"], how="inner"
    )[["p_partkey", "_gid"]]

    joined_ids = ps_filtered.merge(
        part_gid,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["_gid", "ps_suppkey"]]

    if len(joined_ids) == 0:
        return _empty_result()

    sorted_pairs = (
        joined_ids.sort_values(by=["_gid", "ps_suppkey"], ascending=[True, True])
        .reset_index(drop=True)
    )

    group_ids_t = torch.as_tensor(sorted_pairs["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(sorted_pairs["ps_suppkey"].to_cupy(), dtype=torch.int64)

    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    result = cudf.DataFrame(
        {
            "p_brand": group_df["p_brand"],
            "p_type": group_df["p_type"],
            "p_size": group_df["p_size"],
            "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
        }
    )

    result = result[result["supplier_cnt"] > 0]
    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
