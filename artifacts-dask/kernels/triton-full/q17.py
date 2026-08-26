import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q17_inverse_sum_kernel(
    quantity_ptr,
    price_ptr,
    inverse_ptr,
    threshold_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    inv = tl.load(inverse_ptr + offs, mask=mask, other=0)
    threshold = tl.load(threshold_ptr + inv, mask=mask, other=0.0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    keep = mask & (qty < threshold)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    vals = tl.where(keep, price, 0.0)
    tl.atomic_add(out_ptr, tl.sum(vals))
'''


_KERNEL_MODULE: Any = None


def _load_kernels() -> Any:
    """Write Triton source to an on-disk Python module and import it for JIT."""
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
    """Lazily load Triton kernels; module state stores compiled kernels only."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _query_core_avg_inverse(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor aggregate for the correlated average.

    Runs eagerly on Torch tensors converted from the already materialized
    qualifying lineitem cuDF frame. It computes sorted keys, the per-row inverse
    mapping, SUM(l_quantity), and COUNT(*) per l_partkey. The inverse is reused by
    the Triton final kernel, avoiding a second threshold join/materialization.
    """
    keys, inverse = torch.unique(l_partkey, return_inverse=True)

    qty_sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=l_quantity.device)
    row_counts = torch.zeros(keys.shape[0], dtype=torch.int64, device=l_partkey.device)

    qty_sums.scatter_add_(0, inverse, l_quantity)
    row_counts.scatter_add_(
        0,
        inverse,
        torch.ones(l_partkey.shape[0], dtype=torch.int64, device=l_partkey.device),
    )

    return keys, inverse, qty_sums, row_counts


def _query_core_main_inverse(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    inverse: torch.Tensor,
    qty_threshold_by_key: torch.Tensor,
) -> torch.Tensor:
    """
    Pure GPU tensor/Triton final scan.

    Triton fuses threshold lookup through the per-row inverse mapping, the
    `l_quantity < 0.2 * avg(l_quantity)` predicate, and the FP64
    SUM(l_extendedprice) into one memory-bound pass. This avoids the reference's
    second dask-cuDF threshold join and Torch boolean-mask temporary.
    """
    import triton

    n = int(l_quantity.numel())
    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    if n == 0:
        return out.squeeze(0)

    block_size = 4096
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._q17_inverse_sum_kernel[grid](
        l_quantity,
        l_extendedprice,
        inverse,
        qty_threshold_by_key,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return out.squeeze(0)


def _compute_joined_qualifying_lineitems(
    df_lineitem: dask_cudf.DataFrame,
    df_part: dask_cudf.DataFrame,
    brand: str,
    container: str,
) -> cudf.DataFrame:
    """
    Dask-cuDF stage that performs the brand/container filter and one part-key join.

    The reference uses the same qualifying lineitem join in both the average and
    final phases, causing the lazy join to be rebuilt for separate computations.
    This helper materializes only the filtered join output once inside
    `run_query`; for Q17 this output is small relative to the fact table.
    """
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
    return df_joined.compute()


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
        Dask-cuDF filters `part` by brand/container, prunes `lineitem`, performs
        the qualifying part-key join, and materializes that small joined result
        once per call. This removes the reference plan's repeated lazy join work
        across the average and final phases.

        After materialization, partition/eager cuDF columns are converted to GPU
        Torch tensors. Torch computes the variable-cardinality per-partkey
        SUM/COUNT and per-row inverse mapping. The final hot path is Triton: a
        fused kernel uses the inverse mapping to load each row's threshold,
        applies the quantity predicate, and reduces extended price in FP64 in one
        pass. No query result or input-derived intermediate is cached across
        `run_query` calls.

    Params:
        brand (str): p_brand literal, default 'Brand#23'.
        container (str): p_container literal, default 'MED BOX'.
        avg_factor (float): correlated average multiplier, default 0.2.
        yearly_divisor (float): final divisor, default 7.0.
    """
    df_joined = _compute_joined_qualifying_lineitems(
        tables["lineitem"],
        tables["part"],
        brand,
        container,
    )

    if df_joined.shape[0] == 0:
        return 0.0

    l_partkey_t = torch.as_tensor(df_joined["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_joined["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(
        df_joined["l_extendedprice"].to_cupy(), dtype=torch.float64
    )

    _, inverse_t, qty_sums_t, row_counts_t = _query_core_avg_inverse(
        l_partkey_t,
        l_quantity_t,
    )

    qty_threshold_t = float(avg_factor) * (
        qty_sums_t / row_counts_t.to(dtype=torch.float64)
    )

    total_t = _query_core_main_inverse(
        l_quantity_t,
        l_extendedprice_t,
        inverse_t,
        qty_threshold_t,
    )
    return float(total_t.item()) / yearly_divisor
