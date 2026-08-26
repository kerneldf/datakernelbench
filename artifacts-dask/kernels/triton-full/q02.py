import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _eq_mask_kernel(
    supplycost_ptr,
    min_supplycost_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    supplycost = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    min_supplycost = tl.load(min_supplycost_ptr + offs, mask=mask, other=1.0)
    keep = supplycost == min_supplycost

    tl.store(out_ptr + offs, keep, mask=mask)
'''


_KERNEL_MODULE: Any = None


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them lazily on each worker."""
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_q2_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q2_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    """Return the lazily loaded Triton module; only compiled code is cached, never query data."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _empty_supplier_frame() -> cudf.DataFrame:
    """Create an empty supplier/nation projection with stable dtypes for dask metadata and empties."""
    return cudf.DataFrame(
        {
            "s_suppkey": cudf.Series([], dtype="int64"),
            "s_acctbal": cudf.Series([], dtype="float64"),
            "s_name": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "s_comment": cudf.Series([], dtype="object"),
            "n_name": cudf.Series([], dtype="object"),
        }
    )


def _empty_min_frame() -> cudf.DataFrame:
    """Create an empty per-part minimum frame with stable dtypes."""
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series([], dtype="int64"),
            "min_supplycost": cudf.Series([], dtype="float64"),
        }
    )


def _empty_final_frame() -> cudf.DataFrame:
    """Create an empty final result frame with the exact SELECT column order and dtypes."""
    return cudf.DataFrame(
        {
            "s_acctbal": cudf.Series([], dtype="float64"),
            "s_name": cudf.Series([], dtype="object"),
            "n_name": cudf.Series([], dtype="object"),
            "p_partkey": cudf.Series([], dtype="int64"),
            "p_mfgr": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "s_comment": cudf.Series([], dtype="object"),
        }
    )


def _region_nation_constants(
    df_region: dask_cudf.DataFrame,
    df_nation: dask_cudf.DataFrame,
    region_name: str,
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """
    Compute tiny region/nation dimensions on the host.

    This runs only over TPC-H's 5 region rows and 25 nation rows, avoiding a distributed
    supplier-region-nation join. The returned Python tuples are pickle-safe dask arguments.
    """
    region_small = df_region[["r_regionkey", "r_name"]].compute()
    nation_small = df_nation[["n_nationkey", "n_name", "n_regionkey"]].compute()

    matched_regions = region_small[region_small["r_name"] == region_name]
    if matched_regions.shape[0] == 0:
        return (), ()

    matched_nations = nation_small[
        nation_small["n_regionkey"].isin(matched_regions["r_regionkey"])
    ][["n_nationkey", "n_name"]]

    if matched_nations.shape[0] == 0:
        return (), ()

    pdf = matched_nations.to_pandas()
    keys = tuple(int(x) for x in pdf["n_nationkey"].tolist())
    names = tuple(str(x) for x in pdf["n_name"].tolist())
    return keys, names


def _process_partition_supplier_region(
    df_part: cudf.DataFrame,
    nation_keys: tuple[int, ...],
    nation_names: tuple[str, ...],
) -> cudf.DataFrame:
    """
    Partition cuDF stage for suppliers.

    Runs inside dask workers on one eager cuDF supplier partition. It filters suppliers to
    the precomputed region nation keys and joins a tiny in-partition mapping to attach
    n_name. This replaces distributed joins against the tiny region/nation tables.
    """
    if len(nation_keys) == 0 or df_part.shape[0] == 0:
        return _empty_supplier_frame()

    base_cols = [
        "s_suppkey",
        "s_nationkey",
        "s_acctbal",
        "s_name",
        "s_address",
        "s_phone",
        "s_comment",
    ]
    out_cols = [
        "s_suppkey",
        "s_acctbal",
        "s_name",
        "s_address",
        "s_phone",
        "s_comment",
        "n_name",
    ]

    filtered = df_part[df_part["s_nationkey"].isin(list(nation_keys))][base_cols]
    if filtered.shape[0] == 0:
        return _empty_supplier_frame()

    mapping = cudf.DataFrame(
        {
            "s_nationkey": cudf.Series(list(nation_keys), dtype="int64"),
            "n_name": cudf.Series(list(nation_names), dtype="object"),
        }
    )
    merged = filtered.merge(mapping, on="s_nationkey", how="inner")
    if merged.shape[0] == 0:
        return _empty_supplier_frame()
    return merged[out_cols].reset_index(drop=True)


def _process_partition_min(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF aggregation stage.

    Runs inside dask workers on candidate rows. For the variable-cardinality per-part
    minimum, cuDF groupby is used instead of unbounded atomics. This is faster than the
    reference Torch unique/scatter path and emits only one local minimum row per part for
    the following small dask reduction.
    """
    if df_part.shape[0] == 0:
        return _empty_min_frame()

    mins = (
        df_part.groupby("ps_partkey")["ps_supplycost"]
        .min()
        .reset_index()
        .rename(columns={"ps_supplycost": "min_supplycost"})
    )
    return mins


def _launch_equal_mask(
    ps_supplycost: torch.Tensor,
    min_supplycost: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU tensor stage using Triton.

    Launches one fused coalesced pass that compares ps_supplycost with the global
    min_supplycost and writes a boolean mask, avoiding a PyTorch elementwise kernel in the
    final candidate filter.
    """
    n = int(ps_supplycost.numel())
    out = torch.empty((n,), dtype=torch.bool, device=ps_supplycost.device)
    if n == 0:
        return out

    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._eq_mask_kernel[grid](
        ps_supplycost,
        min_supplycost,
        out,
        n,
        BLOCK_SIZE=block_size,
    )
    return out


def _query_core_final(
    ps_supplycost: torch.Tensor,
    min_supplycost: torch.Tensor,
) -> torch.Tensor:
    """
    Pure tensor query core.

    Inputs are 1D GPU tensors from a cudf partition. The hot equality predicate is executed
    by a Triton kernel in one fused memory pass.
    """
    return _launch_equal_mask(ps_supplycost, min_supplycost)


def _process_partition_final(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition final filter/projection stage.

    Runs inside dask workers on a cudf partition after candidate rows have been joined with
    global minima. Numeric columns are exposed as Torch GPU tensors, Triton builds the
    equality mask, and cudf applies the mask/projection to preserve string columns and the
    exact SQL output schema.
    """
    out_columns = [
        "s_acctbal",
        "s_name",
        "n_name",
        "p_partkey",
        "p_mfgr",
        "s_address",
        "s_phone",
        "s_comment",
    ]

    if df_part.shape[0] == 0:
        return _empty_final_frame()

    df_work = df_part.reset_index(drop=True)
    keep_t = _query_core_final(
        torch.as_tensor(df_work["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["min_supplycost"].to_cupy(), dtype=torch.float64),
    )
    keep = cudf.Series(keep_t)
    return df_work[keep][out_columns].reset_index(drop=True)


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    p_size: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_acctbal,
            s_name,
            n_name,
            p_partkey,
            p_mfgr,
            s_address,
            s_phone,
            s_comment
        FROM
            part,
            supplier,
            partsupp,
            nation,
            region
        WHERE
            p_partkey = ps_partkey
            AND s_suppkey = ps_suppkey
            AND p_size = 15
            AND p_type LIKE '%BRASS'
            AND s_nationkey = n_nationkey
            AND n_regionkey = r_regionkey
            AND r_name = 'EUROPE'
            AND ps_supplycost = (
                SELECT min(ps_supplycost)
                FROM partsupp, supplier, nation, region
                WHERE
                    p_partkey = ps_partkey
                    AND s_suppkey = ps_suppkey
                    AND s_nationkey = n_nationkey
                    AND n_regionkey = r_regionkey
                    AND r_name = 'EUROPE'
            )
        ORDER BY
            s_acctbal DESC,
            n_name,
            s_name,
            p_partkey
        LIMIT 100;

    Description:
        TPC-H Q2 minimum-cost supplier query. Dask-cuDF performs lazy column pruning,
        string filtering, large joins, and the final global sort/head. The tiny
        region/nation dimensions are computed each call and converted to pickle-safe Python
        tuples so supplier partitions can be filtered without distributed tiny-table joins.
        Candidate rows are locally reduced with cuDF groupby because the GROUP BY key range
        is variable/large, then dask-cuDF globally reduces those partial minima. The final
        ps_supplycost = min_supplycost predicate runs per partition as a fused Triton GPU
        tensor kernel, producing a boolean mask in one coalesced pass with no PyTorch
        temporary expression graph. Compared with the reference, this removes the expensive
        Torch unique/scatter local-min path and reduces tiny-dimension join overhead while
        preserving exact output columns, dtypes, ordering, and limit semantics.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): Lazy TPC-H input tables.
        p_size (int): Required part size literal.
        type_suffix (str): Suffix implementing p_type LIKE '%BRASS'.
        region_name (str): Region name literal.
        limit (int): Number of ordered rows to return.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    nation_keys, nation_names = _region_nation_constants(
        df_region,
        df_nation,
        region_name,
    )

    df_part_filtered = df_part[
        (df_part["p_size"] == p_size) & (df_part["p_type"].str.endswith(type_suffix))
    ][["p_partkey", "p_mfgr"]]

    supplier_meta = _empty_supplier_frame()
    df_europe_supplier = df_supplier[
        [
            "s_suppkey",
            "s_nationkey",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
        ]
    ].map_partitions(
        _process_partition_supplier_region,
        nation_keys,
        nation_names,
        meta=supplier_meta,
    )

    df_relevant_partsupp = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    ].merge(
        df_part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
    )

    df_candidates = df_relevant_partsupp.merge(
        df_europe_supplier,
        left_on="ps_suppkey",
        right_on="s_suppkey",
    )[
        [
            "ps_partkey",
            "ps_suppkey",
            "ps_supplycost",
            "p_partkey",
            "p_mfgr",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
            "n_name",
        ]
    ]

    meta_min = _empty_min_frame()
    partial_mins = df_candidates[["ps_partkey", "ps_supplycost"]].map_partitions(
        _process_partition_min,
        meta=meta_min,
    )

    global_mins = (
        partial_mins.groupby("ps_partkey")["min_supplycost"]
        .min()
        .reset_index()
    )

    df_with_min = df_candidates.merge(global_mins, on="ps_partkey")

    meta_final = _empty_final_frame()
    final_rows = df_with_min.map_partitions(
        _process_partition_final,
        meta=meta_final,
    )

    ordered = final_rows.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    )

    result = ordered.head(n=limit, compute=True)
    return result.reset_index(drop=True)
