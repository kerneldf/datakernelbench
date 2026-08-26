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
def _count_by_inverse_kernel(
    inverse_ptr,
    row_counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    idx = tl.load(inverse_ptr + offs, mask=mask, other=0)
    one_i64 = tl.full((BLOCK_SIZE,), 1, tl.int64)
    tl.atomic_add(row_counts_ptr + idx, one_i64, mask=mask)


@triton.jit
def _main_sum_kernel(
    quantity_ptr,
    price_ptr,
    threshold_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    threshold = tl.load(threshold_ptr + offs, mask=mask, other=0.0)
    keep = mask & (quantity < threshold)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    vals = tl.where(keep, price, 0.0)
    block_sum = tl.sum(vals, axis=0)
    tl.atomic_add(out_ptr, block_sum)
'''


_KERNEL_MODULE: Any | None = None


def _load_kernels() -> Any:
    """Write Triton JIT kernels to an on-disk Python module and import lazily."""
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_q17_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q17_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    """Return lazily loaded Triton kernels; cache only kernel handles, not data."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_count_by_inverse(
    inverse: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    """
    GPU tensor level: count dense inverse ids with a single Triton atomic pass.

    The expensive variable-cardinality dictionary is still produced by torch.unique,
    but this avoids the reference path's allocation of an all-ones tensor plus a second
    PyTorch scatter_add_ launch for row counts.
    """
    row_counts = torch.zeros(n_groups, dtype=torch.int64, device=inverse.device)
    n = int(inverse.numel())
    if n == 0 or n_groups == 0:
        return row_counts

    block_size = 1024
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._count_by_inverse_kernel[grid](
        inverse,
        row_counts,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return row_counts


def _launch_main_sum(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    qty_threshold: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor level: fused Triton filter/project/reduce for the final Q17 scan.

    Quantity and threshold are read once, l_extendedprice is conditionally loaded only
    for passing lanes, and each tile contributes one FP64 atomic aggregate. This removes
    PyTorch's boolean mask and filtered-price temporary from the memory-bound hot path.
    """
    n = int(l_quantity.numel())
    out = torch.zeros(1, dtype=torch.float64, device=l_quantity.device)
    if n == 0:
        return out[0]

    block_size = 1024
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._main_sum_kernel[grid](
        l_quantity,
        l_extendedprice,
        qty_threshold,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return out[0]


def _query_core_avg(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for the per-partition correlated-average stage.

    Runs torch.unique for the unbounded l_partkey grouping dictionary, uses PyTorch's
    optimized FP64 scatter for quantity sums, and uses a Triton fused count kernel for
    row counts. This preserves the reference return tuple while reducing one temporary
    allocation and one scatter kernel in the partition aggregate path.
    """
    keys, inverse = torch.unique(l_partkey, return_inverse=True)

    qty_sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=l_quantity.device)
    qty_sums.scatter_add_(0, inverse, l_quantity)

    row_counts = _launch_count_by_inverse(inverse, int(keys.shape[0]))

    return keys, qty_sums, row_counts


def _process_partition_avg(
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    l_partkey_t = torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64)

    keys_t, qty_sums_t, row_counts_t = _query_core_avg(l_partkey_t, l_quantity_t)

    return cudf.DataFrame(
        {
            "l_partkey": cudf.Series(keys_t),
            "qty_sum": cudf.Series(qty_sums_t),
            "row_count": cudf.Series(row_counts_t),
        }
    )


def _query_core_main(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    qty_threshold: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor core for the final correlated-threshold aggregation.

    Runs one Triton kernel over 1D tensors, fusing predicate evaluation, conditional
    extended-price loading, and FP64 reduction to reduce HBM traffic and avoid PyTorch
    mask/indexing temporaries.
    """
    return _launch_main_sum(l_quantity, l_extendedprice, qty_threshold)


def _process_partition_main(
    df_part: cudf.DataFrame,
) -> float:
    if df_part.shape[0] == 0:
        return 0.0

    result_t = _query_core_main(
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["qty_threshold"].to_cupy(), dtype=torch.float64),
    )
    return float(result_t.item())


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    brand: str = "Brand#23",
    container: str = "MED BOX",
    avg_factor: float = 0.2,
    yearly_divisor: float = 7.0,
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM
            lineitem,
            part
        WHERE
            p_partkey = l_partkey
            AND p_brand = 'Brand#23'
            AND p_container = 'MED BOX'
            AND l_quantity < (
                SELECT
                    0.2 * avg(l_quantity)
                FROM
                    lineitem
                WHERE
                    l_partkey = p_partkey
            );

    Description:
        Implements TPC-H Q17-style correlated average filtering. The filtered part table is
        joined lazily with lineitem to restrict to qualifying part keys. A first Torch
        map_partitions stage computes partition-local SUM(l_quantity) and COUNT(*) per
        l_partkey. Dask reduces those partials into a small per-part threshold table.
        A second lazy join attaches the threshold to qualifying lineitems, and a second
        Torch map_partitions stage computes the filtered extended-price sum. The final
        scalar is divided by 7.0.

    Params:
        brand (str): p_brand literal, default 'Brand#23'.
        container (str): p_container literal, default 'MED BOX'.
        avg_factor (float): correlated average multiplier, default 0.2.
        yearly_divisor (float): final divisor, default 7.0.
    """
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    df_part_keys = df_part[
        (df_part["p_brand"] == brand) & (df_part["p_container"] == container)
    ][["p_partkey"]]
    df_part_keys = df_part_keys.rename(columns={"p_partkey": "l_partkey"})
    df_part_keys = df_part_keys.assign(
        l_partkey=df_part_keys["l_partkey"].astype("int64")
    )

    df_lineitem_pruned = df_lineitem[["l_partkey", "l_quantity", "l_extendedprice"]]
    df_lineitem_pruned = df_lineitem_pruned.assign(
        l_partkey=df_lineitem_pruned["l_partkey"].astype("int64")
    )

    df_joined = df_lineitem_pruned.merge(df_part_keys, on="l_partkey", how="inner")[
        ["l_partkey", "l_quantity", "l_extendedprice"]
    ]

    meta_avg = cudf.DataFrame(
        {
            "l_partkey": cudf.Series(dtype="int64"),
            "qty_sum": cudf.Series(dtype="float64"),
            "row_count": cudf.Series(dtype="int64"),
        }
    )

    partials_avg = df_joined[["l_partkey", "l_quantity"]].map_partitions(
        _process_partition_avg,
        meta=meta_avg,
    )

    avg_stats = (
        partials_avg.groupby("l_partkey")
        .agg({"qty_sum": "sum", "row_count": "sum"})
        .compute()
        .reset_index()
    )

    if avg_stats.shape[0] == 0:
        return 0.0

    avg_stats["qty_threshold"] = avg_factor * (
        avg_stats["qty_sum"] / avg_stats["row_count"].astype("float64")
    )

    df_threshold = dask_cudf.from_cudf(
        avg_stats[["l_partkey", "qty_threshold"]],
        npartitions=1,
    )

    df_main = df_joined.merge(df_threshold, on="l_partkey", how="inner")[
        ["l_quantity", "l_extendedprice", "qty_threshold"]
    ]

    partials_main = df_main.map_partitions(
        _process_partition_main,
        meta=float,
    )

    total_extendedprice = float(partials_main.sum().compute())
    return total_extendedprice / yearly_divisor
