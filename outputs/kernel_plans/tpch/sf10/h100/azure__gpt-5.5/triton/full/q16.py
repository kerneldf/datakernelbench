import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _count_sorted_unique_pairs_kernel(
    gid_ptr,
    supp_ptr,
    counts_ptr,
    n_elements: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    gid = tl.load(gid_ptr + offs, mask=mask, other=-1)
    supp = tl.load(supp_ptr + offs, mask=mask, other=-1)

    prev_offs = tl.where(offs > 0, offs - 1, 0)
    prev_mask = mask & (offs > 0)
    prev_gid = tl.load(gid_ptr + prev_offs, mask=prev_mask, other=-2)
    prev_supp = tl.load(supp_ptr + prev_offs, mask=prev_mask, other=-2)

    is_unique = mask & ((offs == 0) | (gid != prev_gid) | (supp != prev_supp))
    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    tl.atomic_add(counts_ptr + gid, one, sem="relaxed", mask=is_unique)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q16_triton_")
    path = os.path.join(tmpdir, "_q16_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q16_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result() -> cudf.DataFrame:
    """Create the correctly typed empty cuDF result on the host/cuDF side."""
    return cudf.DataFrame(
        {
            "p_brand": cudf.Series([], dtype="object"),
            "p_type": cudf.Series([], dtype="object"),
            "p_size": cudf.Series([], dtype="int64"),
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
    Count distinct suppliers per integer group with one Triton GPU pass.

    The input pairs must already be sorted by (group_id, ps_suppkey), typically by
    cuDF's GPU sort.  Triton then scans the sorted pair stream once: a row is a new
    distinct (group, supplier) pair iff it differs from the previous row, and the
    kernel atomically increments that group's int64 count.  This replaces the
    reference PyTorch stack + unique(dim=0) + scatter sequence with a fused,
    memory-bound GPU scan and avoids materializing PyTorch's unique-pair tensor.
    """
    if num_groups <= 0:
        return torch.zeros(0, dtype=torch.int64, device=sorted_group_ids.device)

    n = int(sorted_group_ids.numel())
    counts = torch.zeros(num_groups, dtype=torch.int64, device=sorted_group_ids.device)
    if n == 0:
        return counts

    grid = (triton.cdiv(n, block_size),)
    _K._count_sorted_unique_pairs_kernel[grid](
        sorted_group_ids,
        sorted_supp_ids,
        counts,
        n,
        BLOCK_SIZE=block_size,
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
        TPC-H Q16. cuDF runs the string predicates, supplier anti-filter, joins,
        group-id construction, and final sort because those operations involve
        strings/hash joins and are already GPU-native in cuDF.  The distinct-count
        hot path is rewritten as: cuDF sorts numeric (group_id, ps_suppkey) pairs,
        then one Triton GPU kernel scans the sorted pairs and counts only pair
        boundaries.  This is faster than the reference PyTorch path because it
        avoids torch.stack, torch.unique(dim=0), temporary unique-pair materialization,
        and scatter_add, replacing them with a single coalesced memory-bound Triton
        pass over two int64 columns.

    Params:
        tables (dict[str, cudf.DataFrame]): TPCH tables containing part, partsupp,
            and supplier.
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): p_type prefix excluded by NOT LIKE 'prefix%'.
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for bad supplier
            comments; preserved as in the reference by replacing '%' with '.*'
            and using cuDF str.match.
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

    ps_cols = df_partsupp[["ps_partkey", "ps_suppkey"]]
    ps_filtered = ps_cols.loc[~ps_cols["ps_suppkey"].isin(bad_suppliers)]

    if len(ps_filtered) == 0:
        return _empty_result()

    joined = part_filtered.merge(
        ps_filtered,
        left_on="p_partkey",
        right_on="ps_partkey",
        how="inner",
    )

    if len(joined) == 0:
        return _empty_result()

    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(
        drop=True
    )
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    joined_with_gid = joined.merge(
        group_df, on=["p_brand", "p_type", "p_size"], how="inner"
    )

    num_groups = len(group_df)
    if num_groups == 0 or len(joined_with_gid) == 0:
        return _empty_result()

    pair_df = joined_with_gid[["_gid", "ps_suppkey"]].sort_values(
        by=["_gid", "ps_suppkey"], ascending=[True, True]
    )

    group_ids_t = torch.as_tensor(pair_df["_gid"].to_cupy(), dtype=torch.int64)
    supp_ids_t = torch.as_tensor(pair_df["ps_suppkey"].to_cupy(), dtype=torch.int64)

    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    result = cudf.DataFrame(
        {
            "p_brand": group_df["p_brand"],
            "p_type": group_df["p_type"],
            "p_size": group_df["p_size"],
            "supplier_cnt": cudf.Series(counts_t, dtype="int64"),
        }
    )

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
