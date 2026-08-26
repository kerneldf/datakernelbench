import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _count_distinct_kernel(
    sorted_gid_ptr,    # int64, sorted by (gid, supp)
    sorted_supp_ptr,   # int64, sorted along with gid
    counts_ptr,        # int64, [num_groups]
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # For each row i, increment counts[gid[i]] iff (i==0) or (gid[i],supp[i]) != (gid[i-1],supp[i-1]).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    gid_cur = tl.load(sorted_gid_ptr + offs, mask=mask, other=0)
    supp_cur = tl.load(sorted_supp_ptr + offs, mask=mask, other=0)

    prev_offs = offs - 1
    prev_mask = mask & (offs > 0)
    gid_prev = tl.load(sorted_gid_ptr + prev_offs, mask=prev_mask, other=-1)
    supp_prev = tl.load(sorted_supp_ptr + prev_offs, mask=prev_mask, other=-1)

    is_new = mask & ((offs == 0) | (gid_cur != gid_prev) | (supp_cur != supp_prev))

    # Atomic add 1 to counts[gid_cur] where is_new.
    # Use atomic_add per-lane via mask.
    tl.atomic_add(counts_ptr + gid_cur, tl.where(is_new, 1, 0).to(tl.int64), mask=mask)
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


def _launch_count_distinct(
    sorted_gid: torch.Tensor,
    sorted_supp: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    n = sorted_gid.numel()
    counts = torch.zeros(num_groups, dtype=torch.int64, device=sorted_gid.device)
    if n == 0:
        return counts
    BLOCK_SIZE = 4096
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _K._count_distinct_kernel[grid](
        sorted_gid, sorted_supp, counts, n, BLOCK_SIZE=BLOCK_SIZE,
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
              SELECT s_suppkey FROM supplier WHERE s_comment LIKE '%Customer%Complaints%')
        GROUP BY p_brand, p_type, p_size
        ORDER BY supplier_cnt DESC, p_brand, p_type, p_size;

    Description:
        TPC-H Q16. cuDF handles relational ops (string filters, anti-join via
        isin, hash join part⨝partsupp, factorize group keys). The hot path —
        count(DISTINCT ps_suppkey) per group — is done by:
          1. Sorting (gid, suppkey) packed as a single int64 on GPU (cuDF/cupy).
          2. A fused Triton kernel that scans sorted pairs, detects boundaries
             (new (gid,supp) pair), and atomically increments per-group counts.
        This avoids materializing torch.unique on Nx2 pairs (the reference's
        bottleneck) and turns the distinct-count into a single bandwidth-bound
        pass over packed int64 keys with a fused boundary detect + atomic add.

    Params:
        excluded_brand: brand to exclude.
        excluded_type_prefix: type prefix to exclude (LIKE 'prefix%').
        sizes: allowed p_size values.
        bad_supplier_comment_pattern: SQL LIKE pattern for supplier comments to exclude.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # --- Filter part on cuDF ---
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # --- Bad suppliers ---
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # --- Filter partsupp: exclude bad suppliers (anti-join) ---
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

    # --- Factorize (p_brand, p_type, p_size) into group ids ---
    group_df = (
        joined[["p_brand", "p_type", "p_size"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")
    num_groups = len(group_df)

    joined_with_gid = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    gid = torch.as_tensor(joined_with_gid["_gid"].to_cupy(), dtype=torch.int64)
    supp = torch.as_tensor(joined_with_gid["ps_suppkey"].to_cupy(), dtype=torch.int64)

    # --- Sort (gid, supp) jointly so duplicates are adjacent ---
    # Pack into a single int64 sort key when feasible: gid * (max_supp+1) + supp.
    # supplier count <= ~100k at SF=10; ps_suppkey range fits in ~17 bits.
    # Use a robust packing: shift gid into upper bits using max(supp)+1.
    if supp.numel() > 0:
        supp_max = int(supp.max().item())
    else:
        supp_max = 0
    multiplier = supp_max + 1
    # Guard against overflow: gid_max * multiplier + supp_max must fit in int64.
    # gid_max < num_groups (small, < 1e5), multiplier <= ~2e6 → product < 2e11, safe.
    if num_groups * multiplier + supp_max < (1 << 62):
        packed = gid * multiplier + supp
        sorted_packed, _ = torch.sort(packed)
        sorted_gid = sorted_packed // multiplier
        sorted_supp = sorted_packed - sorted_gid * multiplier
    else:
        # Fallback: lexsort via stable sorts (sort by supp then by gid).
        idx = torch.argsort(supp, stable=True)
        gid_s = gid[idx]
        supp_s = supp[idx]
        idx2 = torch.argsort(gid_s, stable=True)
        sorted_gid = gid_s[idx2]
        sorted_supp = supp_s[idx2]

    # --- Triton kernel: count distinct via boundary detection ---
    counts = _launch_count_distinct(sorted_gid, sorted_supp, num_groups)

    # --- Assemble result ---
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"],
        "p_type": group_df["p_type"],
        "p_size": group_df["p_size"],
        "supplier_cnt": cudf.Series(counts, dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
