import os
import re
import tempfile
import importlib.util
import linecache
from typing import Any

import dask
import torch
import cupy as cp
import cudf
import dask_cudf
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _pack_distinct_key_kernel(
    group_id_ptr,
    suppkey_ptr,
    out_key_ptr,
    suppkey_base,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    gid = tl.load(group_id_ptr + offs, mask=mask, other=0).to(tl.int64)
    sid = tl.load(suppkey_ptr + offs, mask=mask, other=0).to(tl.int64)
    base = suppkey_base.to(tl.int64)

    key = gid * base + sid
    tl.store(out_key_ptr + offs, key, mask=mask)
'''


_KERNEL_MODULE: Any = None


def _load_kernels() -> Any:
    """Write Triton kernels to an on-disk module so Triton JIT can compile them."""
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


def _get_kernels() -> Any:
    """Lazily import the Triton kernel module on the active dask CUDA worker."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _empty_key_meta() -> cudf.DataFrame:
    """Return the schema for the packed distinct-key partition output."""
    return cudf.DataFrame({"distinct_key": cudf.Series(dtype="int64")})


def _empty_result() -> cudf.DataFrame:
    """Return an empty result with the query's required columns."""
    return cudf.DataFrame(
        {
            "p_brand": cudf.Series(dtype="object"),
            "p_type": cudf.Series(dtype="object"),
            "p_size": cudf.Series(dtype="int64"),
            "supplier_cnt": cudf.Series(dtype="int64"),
        }
    )


def _query_core_pack_distinct_key(
    group_id: torch.Tensor,
    ps_suppkey: torch.Tensor,
    suppkey_base: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU tensor stage: one Triton pass packs each joined
    (group_id, ps_suppkey) pair into a single int64 distinct key. This replaces
    downstream two-column distinct hashing with one-column hashing while keeping
    the scan fully coalesced and temporary-free.
    """
    n_elements = int(group_id.numel())
    out = torch.empty((n_elements,), dtype=torch.int64, device=group_id.device)
    if n_elements == 0:
        return out

    grid = (triton.cdiv(n_elements, block_size),)
    _get_kernels()._pack_distinct_key_kernel[grid](
        group_id,
        ps_suppkey,
        out,
        int(suppkey_base),
        n_elements,
        BLOCK_SIZE=block_size,
    )
    return out


def _process_partition_pack_distinct_key(
    df_part: cudf.DataFrame,
    suppkey_base: int,
) -> cudf.DataFrame:
    """
    Partition cuDF stage: receives a joined partition containing only integer
    group_id and ps_suppkey columns, converts them to GPU tensors, and launches
    the Triton packing kernel. The returned cuDF partition contains one int64
    key, making the global dask-cuDF drop_duplicates/groupby cheaper than using
    string grouping columns or a two-column distinct key.
    """
    n_rows = int(df_part.shape[0])
    if n_rows == 0:
        return _empty_key_meta()

    group_id_t = torch.as_tensor(df_part["group_id"].to_cupy(), dtype=torch.int64)
    suppkey_t = torch.as_tensor(df_part["ps_suppkey"].to_cupy(), dtype=torch.int64)

    key_t = _query_core_pack_distinct_key(group_id_t, suppkey_t, int(suppkey_base))
    key_cp = cp.from_dlpack(key_t)
    return cudf.DataFrame({"distinct_key": cudf.Series(key_cp)})


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    complaint_token_1: str = "Customer",
    complaint_token_2: str = "Complaints",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            p_brand,
            p_type,
            p_size,
            count(DISTINCT ps_suppkey) AS supplier_cnt
        FROM
            partsupp,
            part
        WHERE
            p_partkey = ps_partkey
            AND p_brand <> 'Brand#45'
            AND p_type NOT LIKE 'MEDIUM POLISHED%'
            AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
            AND ps_suppkey NOT IN (
                SELECT
                    s_suppkey
                FROM
                    supplier
                WHERE
                    s_comment LIKE '%Customer%Complaints%')
        GROUP BY
            p_brand,
            p_type,
            p_size
        ORDER BY
            supplier_cnt DESC,
            p_brand,
            p_type,
            p_size;

    Description:
        dask-cuDF orchestrates supplier filtering, partsupp scanning, the join,
        global distinct, groupby, and final materialization. The selective part
        dimension is filtered eagerly once per call, then its string
        (p_brand, p_type, p_size) groups are encoded to compact integer group_id
        values before joining with partsupp. Each joined partition is processed
        by a Triton fused tensor kernel that packs (group_id, ps_suppkey) into a
        single int64 distinct_key. dask-cuDF then performs COUNT(DISTINCT) using
        this single integer key and maps the small final counts back to strings.
        This is faster than the reference because the large join/distinct path
        avoids carrying and hashing variable-width string columns and avoids the
        Torch stack/unique/scatter partition-local deduplication.

    Params:
        excluded_brand (str): Brand value excluded by p_brand <> literal.
        excluded_type_prefix (str): Prefix excluded by p_type NOT LIKE '<prefix>%'.
        sizes (tuple[int, ...]): Literal p_size IN-list.
        complaint_token_1 (str): First token in supplier complaint LIKE pattern.
        complaint_token_2 (str): Second token in supplier complaint LIKE pattern.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    complaint_pattern = (
        re.escape(complaint_token_1) + ".*" + re.escape(complaint_token_2)
    )

    bad_expr = df_supplier[
        df_supplier["s_comment"].str.contains(complaint_pattern, regex=True)
    ][["s_suppkey"]]
    max_suppkey_expr = df_supplier["s_suppkey"].max()
    bad_suppkeys, max_suppkey = dask.compute(bad_expr, max_suppkey_expr)
    suppkey_base = int(max_suppkey) + 1
    if suppkey_base <= 0:
        suppkey_base = 1

    size_values = list(sizes)

    df_part_sized = df_part[df_part["p_size"].isin(size_values)]
    df_part_filtered_ddf = df_part_sized[
        (df_part_sized["p_brand"] != excluded_brand)
        & (~df_part_sized["p_type"].str.startswith(excluded_type_prefix))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    part_filtered = df_part_filtered_ddf.compute()
    if part_filtered.shape[0] == 0:
        return _empty_result()

    p_brand_cat = part_filtered["p_brand"].astype("category")
    p_type_cat = part_filtered["p_type"].astype("category")
    brand_code = p_brand_cat.cat.codes.astype("int64")
    type_code = p_type_cat.cat.codes.astype("int64")

    type_base = int(type_code.max()) + 1
    size_base = int(part_filtered["p_size"].max()) + 1
    if type_base <= 0:
        type_base = 1
    if size_base <= 0:
        size_base = 1

    part_filtered["group_id"] = (
        (brand_code * type_base + type_code) * size_base
        + part_filtered["p_size"].astype("int64")
    ).astype("int64")

    groups = part_filtered[
        ["group_id", "p_brand", "p_type", "p_size"]
    ].drop_duplicates(subset=["group_id"])

    part_map = part_filtered[["p_partkey", "group_id"]]
    nparts = int(getattr(df_partsupp, "npartitions", 1))
    if nparts < 1:
        nparts = 1
    part_map_ddf = dask_cudf.from_cudf(part_map, npartitions=nparts)

    df_partsupp_filtered = df_partsupp[["ps_partkey", "ps_suppkey"]]
    if bad_suppkeys.shape[0] > 0:
        df_partsupp_filtered = df_partsupp_filtered[
            ~df_partsupp_filtered["ps_suppkey"].isin(bad_suppkeys["s_suppkey"])
        ]

    joined_int = df_partsupp_filtered.merge(
        part_map_ddf,
        left_on="ps_partkey",
        right_on="p_partkey",
    )[["group_id", "ps_suppkey"]]

    packed = joined_int.map_partitions(
        _process_partition_pack_distinct_key,
        int(suppkey_base),
        meta=_empty_key_meta(),
    )

    distinct_keys = packed.drop_duplicates(subset=["distinct_key"])
    distinct_keys = distinct_keys.assign(
        group_id=(distinct_keys["distinct_key"] // int(suppkey_base)).astype("int64")
    )

    grouped = (
        distinct_keys.groupby("group_id")["distinct_key"]
        .count()
        .reset_index()
        .rename(columns={"distinct_key": "supplier_cnt"})
    )

    counts = grouped.compute()
    if counts.shape[0] == 0:
        return _empty_result()

    result = counts.merge(groups, on="group_id", how="left")[
        ["p_brand", "p_type", "p_size", "supplier_cnt"]
    ]

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
