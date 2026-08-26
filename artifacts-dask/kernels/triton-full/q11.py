from __future__ import annotations

import importlib.util
import linecache
import os
import tempfile
from types import ModuleType
from typing import Any

import cudf
import dask_cudf
import numpy as np
import torch


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _partsupp_dense_agg_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_supplycost_ptr,
    ps_availqty_ptr,
    supplier_mask_ptr,
    out_values_ptr,
    n_rows: tl.constexpr,
    supplier_mask_len: tl.constexpr,
    n_parts: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_rows

    suppkey = tl.load(ps_suppkey_ptr + offs, mask=row_mask, other=supplier_mask_len)
    supp_in_bounds = row_mask & (suppkey >= 0) & (suppkey < supplier_mask_len)
    is_target_supplier = tl.load(supplier_mask_ptr + suppkey, mask=supp_in_bounds, other=0)
    keep_supplier = supp_in_bounds & (is_target_supplier != 0)

    partkey = tl.load(ps_partkey_ptr + offs, mask=keep_supplier, other=0)
    keep = keep_supplier & (partkey > 0) & (partkey <= n_parts)

    supplycost = tl.load(ps_supplycost_ptr + offs, mask=keep, other=0.0)
    availqty_i64 = tl.load(ps_availqty_ptr + offs, mask=keep, other=0)
    value = supplycost * availqty_i64.to(tl.float64)

    tl.atomic_add(out_values_ptr + partkey, value, sem="relaxed", mask=keep)
'''


_KERNEL_MODULE: ModuleType | None = None


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them lazily on the worker."""
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_q11_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q11_kernels", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> ModuleType:
    """Return the lazily loaded Triton module; only compiled kernel handles are cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _empty_result() -> cudf.DataFrame:
    """Create an empty result frame with the exact SQL output schema."""
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(dtype="int64"),
            "value": cudf.Series(dtype="float64"),
        }
    )


def _build_supplier_mask_bytes(
    df_supplier: dask_cudf.DataFrame,
    df_nation: dask_cudf.DataFrame,
    nation_name: str,
) -> tuple[bytes, int]:
    """
    Dask/cuDF dimension-side preparation.

    The nation predicate is evaluated on the small nation table, then supplier is
    scanned once to produce a compact host byte-mask where mask[s_suppkey] == 1
    for suppliers in the requested nation. The mask is pickle-safe for Dask task
    arguments and is copied to GPU inside each partsupp partition task.
    """
    nation_keys = df_nation[df_nation["n_name"] == nation_name]["n_nationkey"].compute()
    if len(nation_keys) == 0:
        return b"\x00", 1

    nation_key = int(nation_keys.iloc[0])
    supplier_keys = df_supplier[df_supplier["s_nationkey"] == nation_key][
        "s_suppkey"
    ].compute()

    if len(supplier_keys) == 0:
        return b"\x00", 1

    supplier_keys_host = supplier_keys.to_pandas().to_numpy(dtype=np.int64, copy=False)
    max_suppkey = int(supplier_keys_host.max())
    mask = np.zeros(max_suppkey + 1, dtype=np.uint8)
    mask[supplier_keys_host] = 1
    return mask.tobytes(), int(mask.shape[0])


def _query_core_agg(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    supplier_mask: torch.Tensor,
    supplier_mask_len: int,
    n_parts: int,
    block_size: int,
) -> torch.Tensor:
    """
    GPU tensor hot path.

    A single Triton kernel scans a partsupp partition, checks the supplier nation
    membership byte-mask, conditionally loads cost/quantity only for matching
    suppliers, computes ps_supplycost * ps_availqty in float64, and atomically
    accumulates into a dense value array indexed by ps_partkey. This avoids the
    large partsupp-supplier join and the per-partition torch.unique/scatter path.
    """
    import triton

    device = ps_partkey.device
    values = torch.zeros(n_parts + 1, dtype=torch.float64, device=device)
    n_rows = int(ps_partkey.numel())
    if n_rows == 0 or n_parts <= 0 or supplier_mask_len <= 0:
        return values

    grid = (triton.cdiv(n_rows, block_size),)
    _get_kernels()._partsupp_dense_agg_kernel[grid](
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        ps_availqty,
        supplier_mask,
        values,
        n_rows,
        supplier_mask_len,
        n_parts,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return values


def _process_partition_agg(
    df_part: cudf.DataFrame,
    supplier_mask_bytes: bytes,
    supplier_mask_len: int,
    n_parts: int,
    block_size: int,
) -> cudf.DataFrame:
    """
    Partition-level cuDF -> tensor -> Triton -> cuDF bridge.

    Each eager cuDF partsupp partition is converted to 1D GPU tensors. The Triton
    core returns a dense per-partition aggregate by ps_partkey; this wrapper then
    materializes only positive aggregate rows as a cuDF DataFrame for the final
    small Dask/cuDF reduction.
    """
    if len(df_part) == 0 or n_parts <= 0 or supplier_mask_len <= 1:
        return _empty_result()

    ps_partkey = torch.as_tensor(df_part["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey = torch.as_tensor(df_part["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost = torch.as_tensor(
        df_part["ps_supplycost"].to_cupy(), dtype=torch.float64
    )
    ps_availqty = torch.as_tensor(df_part["ps_availqty"].to_cupy(), dtype=torch.int64)

    supplier_mask_host = np.frombuffer(supplier_mask_bytes, dtype=np.uint8)
    supplier_mask = torch.tensor(
        supplier_mask_host,
        dtype=torch.uint8,
        device=ps_partkey.device,
    )

    values = _query_core_agg(
        ps_partkey,
        ps_suppkey,
        ps_supplycost,
        ps_availqty,
        supplier_mask,
        supplier_mask_len,
        n_parts,
        block_size,
    )

    partkeys = torch.arange(1, n_parts + 1, dtype=torch.int64, device=values.device)
    out = cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(partkeys),
            "value": cudf.Series(values[1:]),
        }
    )
    out = out[out["value"] > 0.0]
    if len(out) == 0:
        return _empty_result()
    return out[["ps_partkey", "value"]]


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001000000,
    block_size: int = 1024,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            ps_partkey,
            sum(ps_supplycost * ps_availqty) AS value
        FROM
            partsupp,
            supplier,
            nation
        WHERE
            ps_suppkey = s_suppkey
            AND s_nationkey = n_nationkey
            AND n_name = 'GERMANY'
        GROUP BY
            ps_partkey
        HAVING
            sum(ps_supplycost * ps_availqty) > (
                SELECT
                    sum(ps_supplycost * ps_availqty) * 0.0001000000
                FROM
                    partsupp,
                    supplier,
                    nation
                WHERE
                    ps_suppkey = s_suppkey
                    AND s_nationkey = n_nationkey
                    AND n_name = 'GERMANY')
        ORDER BY
            value DESC;

    Description:
        Full-pipeline Q11 implementation. Dask/cuDF first evaluates the small
        nation/supplier dimension predicate and builds a pickle-safe supplier-key
        membership byte-mask. The large partsupp fact table is not joined: each
        partsupp partition is processed by a top-level map_partitions function that
        converts cuDF columns to GPU tensors and launches one fused Triton scan.
        The Triton kernel checks supplier membership, conditionally loads payload
        columns for matching rows, computes the float64 stock value, and atomically
        accumulates into a dense ps_partkey-indexed aggregate. cuDF/Dask then
        performs only the remaining cross-partition reduction, HAVING filter, and
        final sort. This is faster for the memory-bound hot path because it avoids
        materializing the large join and replaces torch.unique/scatter with one
        coalesced fused scan plus sparse atomics.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): Lazy TPC-H tables.
        nation_name (str): Nation name literal used in n_name predicate.
        threshold_fraction (float): Scalar multiplier for the HAVING subquery total.
        block_size (int): Triton rows per program for the fused partsupp scan.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    supplier_mask_bytes, supplier_mask_len = _build_supplier_mask_bytes(
        df_supplier,
        df_nation,
        nation_name,
    )
    if supplier_mask_len <= 1:
        return _empty_result()

    if "part" in tables:
        n_parts = int(tables["part"].map_partitions(len).sum().compute())
    else:
        n_parts = int(df_partsupp["ps_partkey"].max().compute())

    if n_parts <= 0:
        return _empty_result()

    meta_partials = _empty_result()

    partials = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"]
    ].map_partitions(
        _process_partition_agg,
        supplier_mask_bytes,
        supplier_mask_len,
        n_parts,
        int(block_size),
        meta=meta_partials,
    )

    if df_partsupp.npartitions == 1:
        grouped_result = partials.compute()
    else:
        grouped_result = (
            partials.groupby("ps_partkey")["value"].sum().reset_index().compute()
        )

    if grouped_result.shape[0] == 0:
        return _empty_result()

    total_value = float(grouped_result["value"].sum())
    threshold = total_value * float(threshold_fraction)

    result = grouped_result[grouped_result["value"] > threshold]
    if result.shape[0] > 0:
        result = result.sort_values("value", ascending=False).reset_index(drop=True)
        return result[["ps_partkey", "value"]]

    return _empty_result()
