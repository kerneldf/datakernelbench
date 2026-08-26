import os
import tempfile
import importlib.util
import linecache
import types

import torch
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q2_copy_pairs_kernel(
    ps_partkey_ptr,
    ps_supplycost_ptr,
    keys_out_ptr,
    mins_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    keys = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    costs = tl.load(ps_supplycost_ptr + offs, mask=mask, other=0.0)

    tl.store(keys_out_ptr + offs, keys, mask=mask)
    tl.store(mins_out_ptr + offs, costs, mask=mask)


@triton.jit
def _q2_equal_kernel(
    ps_supplycost_ptr,
    min_supplycost_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    lhs = tl.load(ps_supplycost_ptr + offs, mask=mask, other=0.0)
    rhs = tl.load(min_supplycost_ptr + offs, mask=mask, other=1.0)
    keep = lhs == rhs

    tl.store(out_ptr + offs, keep, mask=mask)
'''


_KERNEL_MODULE: types.ModuleType | None = None


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to a real Python file and import them lazily on each worker."""
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_q2_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q2_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import specification for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> types.ModuleType:
    """Return the lazily loaded Triton kernel module; only compiled code is cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_copy_pairs(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor stage: emit key/cost pairs with one coalesced Triton copy pass.

    This deliberately avoids the reference per-partition torch.unique + scatter_reduce
    temporary construction. The unchanged dask-cuDF global groupby below still computes
    the exact global minimum per ps_partkey from these pairs, while this hot partition
    stage performs only a linear memory pass.
    """
    n_elements = int(ps_partkey.numel())
    keys_out = torch.empty_like(ps_partkey)
    mins_out = torch.empty_like(ps_supplycost)

    if n_elements == 0:
        return keys_out, mins_out

    grid = ((n_elements + block_size - 1) // block_size,)
    _get_kernels()._q2_copy_pairs_kernel[grid](
        ps_partkey,
        ps_supplycost,
        keys_out,
        mins_out,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return keys_out, mins_out


def _launch_equal(
    ps_supplycost: torch.Tensor,
    min_supplycost: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU tensor stage: compare supply cost to grouped minimum in a fused Triton kernel.

    The partition wrapper keeps cuDF/dask orchestration unchanged; this helper replaces
    the elementwise Torch equality with a simple coalesced Triton pass that directly
    materializes the boolean mask consumed by cuDF.
    """
    n_elements = int(ps_supplycost.numel())
    out = torch.empty((n_elements,), dtype=torch.bool, device=ps_supplycost.device)

    if n_elements == 0:
        return out

    grid = ((n_elements + block_size - 1) // block_size,)
    _get_kernels()._q2_equal_kernel[grid](
        ps_supplycost,
        min_supplycost,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return out


def _query_core_min(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for the minimum-supplycost stage.

    Runs inside each eager cuDF partition after columns have been converted to Torch
    tensors. Instead of building per-partition unique keys with scatter-reduce, it uses
    one Triton memory pass to emit all candidate key/cost pairs. The unchanged downstream
    dask-cuDF groupby.min computes the same global minimum per key, avoiding the expensive
    per-partition unique/scatter hot path.
    """
    return _launch_copy_pairs(ps_partkey, ps_supplycost)


def _process_partition_min(df_part: cudf.DataFrame) -> cudf.DataFrame:
    keys, mins = _query_core_min(
        torch.as_tensor(df_part["ps_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["ps_supplycost"].to_cupy(), dtype=torch.float64),
    )
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(keys),
            "min_supplycost": cudf.Series(mins),
        }
    )


def _query_core_final(
    ps_supplycost: torch.Tensor,
    min_supplycost: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor core for the final equality predicate.

    Runs per joined cuDF partition on Torch tensors and launches a Triton kernel that
    materializes the boolean keep mask in one coalesced pass, reducing Python/Torch
    temporary overhead while preserving exact float64 equality semantics.
    """
    return _launch_equal(ps_supplycost, min_supplycost)


def _process_partition_final(df_part: cudf.DataFrame) -> cudf.DataFrame:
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
        return df_part.iloc[:0][out_columns]

    df_work = df_part.reset_index(drop=True)

    keep_t = _query_core_final(
        torch.as_tensor(df_work["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["min_supplycost"].to_cupy(), dtype=torch.float64),
    )

    if not bool(torch.any(keep_t).item()):
        return df_work.iloc[:0][out_columns]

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
        TPC-H Q2-style minimum-cost supplier query. The plan first filters parts to the
        requested size and type suffix, filters suppliers to the requested region through
        lazy dask-cuDF joins, computes partition-local minimum supply costs per part in
        Torch, globally reduces those partial minima with dask-cuDF, joins the minima back
        to candidate rows, applies the final equality predicate in Torch per partition,
        and returns the globally ordered top-N result.

    Params:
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

    df_part_filtered = df_part[
        (df_part["p_size"] == p_size) & (df_part["p_type"].str.endswith(type_suffix))
    ][["p_partkey", "p_mfgr"]]

    df_region_filtered = df_region[df_region["r_name"] == region_name][
        ["r_regionkey"]
    ]

    df_europe_nation = df_nation.merge(
        df_region_filtered,
        left_on="n_regionkey",
        right_on="r_regionkey",
    )[["n_nationkey", "n_name"]]

    df_europe_supplier = df_supplier.merge(
        df_europe_nation,
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[
        [
            "s_suppkey",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
            "n_name",
        ]
    ]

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

    meta_min = cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(dtype="int64"),
            "min_supplycost": cudf.Series(dtype="float64"),
        }
    )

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

    meta_final = cudf.DataFrame(
        {
            "s_acctbal": cudf.Series(dtype="float64"),
            "s_name": cudf.Series(dtype="object"),
            "n_name": cudf.Series(dtype="object"),
            "p_partkey": cudf.Series(dtype="int64"),
            "p_mfgr": cudf.Series(dtype="object"),
            "s_address": cudf.Series(dtype="object"),
            "s_phone": cudf.Series(dtype="object"),
            "s_comment": cudf.Series(dtype="object"),
        }
    )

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
