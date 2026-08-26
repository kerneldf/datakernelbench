import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import torch
import triton
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _dense_partagg_kernel(
    ps_partkey_ptr,
    ps_supplycost_ptr,
    ps_availqty_ptr,
    sums_ptr,
    overflow_ptr,
    n_elements: tl.constexpr,
    out_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    keys = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    valid = mask & (keys >= 0) & (keys < out_size)

    supplycost = tl.load(ps_supplycost_ptr + offs, mask=valid, other=0.0)
    availqty_i64 = tl.load(ps_availqty_ptr + offs, mask=valid, other=0)
    availqty_f64 = availqty_i64.to(tl.float64)
    value = supplycost * availqty_f64

    tl.atomic_add(sums_ptr + keys, value, sem="relaxed", mask=valid)

    bad = mask & ((keys < 0) | (keys >= out_size))
    bad_count = tl.sum(tl.where(bad, 1, 0))
    tl.atomic_add(overflow_ptr, bad_count, sem="relaxed")
'''


_KERNEL_MODULE: ModuleType | None = None


def _load_kernels() -> ModuleType:
    """Write Triton JIT kernels to a real Python file and import them lazily on each worker."""
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_q11_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q11_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> ModuleType:
    """Return the lazily loaded Triton kernel module; only compiled kernel state is cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_dense_partagg(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    max_key: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU tensor layer: launch one Triton pass over the joined partition.

    The kernel fuses projection `ps_supplycost * ps_availqty` with aggregation into a
    dense key-indexed fp64 accumulator. For TPC-H partsupp, `ps_partkey` is a bounded
    positive integer domain, so this avoids the reference Torch `unique + inverse +
    scatter_add` path and its large temporary inverse vector/sort-like work.
    """
    n = int(ps_partkey.numel())
    out_size = max_key + 1
    sums = torch.zeros(out_size, dtype=torch.float64, device=ps_supplycost.device)
    overflow = torch.zeros(1, dtype=torch.int32, device=ps_supplycost.device)

    if n == 0:
        return sums

    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._dense_partagg_kernel[grid](
        ps_partkey,
        ps_supplycost,
        ps_availqty,
        sums,
        overflow,
        n,
        out_size,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return sums


def _query_core_agg(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor hot path.

    Runs inside each eager cuDF partition after `_process_partition_agg` converts columns
    to Torch tensors. A Triton kernel performs a single coalesced scan of the partition,
    computes `ps_supplycost * ps_availqty` in fp64, and atomically accumulates into a
    dense `ps_partkey` accumulator. Torch is then used only to compact nonzero dense
    groups into the `(keys, sums)` tensor pair expected by the unchanged dask/cuDF plan.
    """
    n = int(ps_partkey.numel())
    if n == 0:
        empty_keys = torch.empty(0, dtype=torch.int64, device=ps_partkey.device)
        empty_sums = torch.empty(0, dtype=torch.float64, device=ps_supplycost.device)
        return empty_keys, empty_sums

    if not ps_partkey.is_contiguous():
        ps_partkey = ps_partkey.contiguous()
    if not ps_supplycost.is_contiguous():
        ps_supplycost = ps_supplycost.contiguous()
    if not ps_availqty.is_contiguous():
        ps_availqty = ps_availqty.contiguous()

    max_key = int(torch.max(ps_partkey).item())
    if max_key < 0:
        empty_keys = torch.empty(0, dtype=torch.int64, device=ps_partkey.device)
        empty_sums = torch.empty(0, dtype=torch.float64, device=ps_supplycost.device)
        return empty_keys, empty_sums

    sums_dense = _launch_dense_partagg(
        ps_partkey,
        ps_supplycost,
        ps_availqty,
        max_key,
    )

    nonzero = sums_dense != 0.0
    keys = torch.nonzero(nonzero, as_tuple=False).squeeze(1).to(torch.int64)
    sums = sums_dense.index_select(0, keys)
    return keys, sums


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    keys, sums = _query_core_agg(
        torch.as_tensor(df_part["ps_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["ps_availqty"].to_cupy(), dtype=torch.int64),
    )
    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(keys),
            "value": cudf.Series(sums),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001000000,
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
        Implements TPC-H Q11-style important stock identification. The nation table is
        filtered lazily to the requested nation, joined through supplier to partsupp,
        then each partition computes Torch local sums of ps_supplycost * ps_availqty
        grouped by ps_partkey. Dask performs the global groupby reduction. The HAVING
        threshold is derived from the global total value multiplied by threshold_fraction,
        and the final materialized cuDF result is filtered and sorted descending by value.

    Params:
        nation_name (str): Nation name literal used in n_name predicate.
        threshold_fraction (float): Scalar multiplier for the HAVING subquery total.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    df_nation_filtered = df_nation[df_nation["n_name"] == nation_name][
        ["n_nationkey"]
    ]

    df_supplier_filtered = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        df_nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[["s_suppkey"]]

    joined = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"]
    ].merge(
        df_supplier_filtered,
        left_on="ps_suppkey",
        right_on="s_suppkey",
    )[["ps_partkey", "ps_supplycost", "ps_availqty"]]

    meta_partials = cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(dtype="int64"),
            "value": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        meta=meta_partials,
    )

    grouped = partials.groupby("ps_partkey")["value"].sum().reset_index()

    total_value = float(grouped["value"].sum().compute())
    threshold = total_value * threshold_fraction

    result_ddf = grouped[grouped["value"] > threshold]
    result = result_ddf.compute()

    if result.shape[0] > 0:
        result = result.sort_values("value", ascending=False).reset_index(drop=True)
    else:
        result = cudf.DataFrame(
            {
                "ps_partkey": cudf.Series(dtype="int64"),
                "value": cudf.Series(dtype="float64"),
            }
        )

    return result
