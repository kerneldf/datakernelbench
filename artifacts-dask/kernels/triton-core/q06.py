from __future__ import annotations

import os
import tempfile
import importlib.util
import linecache
import types

import torch
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q6_product_sum_kernel(
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    partial = tl.sum(price * discount)
    tl.atomic_add(out_ptr, partial, sem="relaxed")
'''


_KERNEL_MODULE: types.ModuleType | None = None


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to a real Python file so worker-side JIT has source."""
    tmpdir = tempfile.mkdtemp(prefix="q6_triton_")
    path = os.path.join(tmpdir, "_q6_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q6_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create import spec for Triton Q6 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> types.ModuleType:
    """Lazily load Triton kernels; only compiled kernel definitions are cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _triton_product_sum(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Runs the final projection/reduction on GPU with Triton.

    The input tensors are the rows that passed the predicates. Triton fuses the
    fp64 multiply and reduction into one pass, avoiding the reference Torch product
    temporary before the scalar sum.
    """
    n = int(l_extendedprice.numel())
    if n == 0:
        return torch.zeros((), dtype=torch.float64, device=l_extendedprice.device)

    out = torch.zeros((1,), dtype=torch.float64, device=l_extendedprice.device)
    grid = ((n + block_size - 1) // block_size,)
    _get_kernels()._q6_product_sum_kernel[grid](
        l_extendedprice,
        l_discount,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return out.squeeze(0)


def _query_core(
    l_ship_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    start_day: int,
    end_day: int,
    discount_low: float,
    discount_high: float,
    quantity_limit: float,
) -> torch.Tensor:
    """
    Tensor-level partition hot path.

    The dask partition wrapper supplies shipdate as integer seconds and passes date
    bounds in the same units, avoiding the partition-wide cuDF day-division kernel.
    Predicates are evaluated on GPU tensors and the selected fp64 projection/sum is
    executed by a fused Triton kernel to reduce temporary HBM traffic.
    """
    mask = (
        (l_ship_day >= start_day)
        & (l_ship_day < end_day)
        & (l_discount >= discount_low)
        & (l_discount <= discount_high)
        & (l_quantity < quantity_limit)
    )
    return _triton_product_sum(l_extendedprice[mask], l_discount[mask])


def _process_partition(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    discount_low: float,
    discount_high: float,
    quantity_limit: float,
) -> float:
    """
    Eager cuDF partition bridge run by dask.

    The datetime64[s] shipdate column is exposed as its int64 seconds representation
    via a CuPy view, and the already computed day bounds are converted to seconds.
    This preserves the SQL date semantics while removing the reference's extra cuDF
    `// 86400` day materialization before the GPU tensor hot path.
    """
    ship_cupy = df_part["l_shipdate"].to_cupy().view("int64")
    start_sec = int(start_day) * 86400
    end_sec = int(end_day) * 86400

    result = _query_core(
        torch.as_tensor(ship_cupy, dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        start_sec,
        end_sec,
        discount_low,
        discount_high,
        quantity_limit,
    )
    return float(result.item())


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    discount_low: float = 0.05,
    discount_high: float = 0.07,
    quantity_limit: float = 24.0,
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice * l_discount) AS revenue
        FROM
            lineitem
        WHERE
            l_shipdate >= CAST('1994-01-01' AS date)
            AND l_shipdate < CAST('1995-01-01' AS date)
            AND l_discount BETWEEN 0.05 AND 0.07
            AND l_quantity < 24;

    Description:
        Computes TPC-H Q6-style revenue. Date literals are normalized once in the
        orchestrator, each lineitem partition is converted to Torch tensors, all
        predicates are applied on GPU tensors, and the selected revenue projection
        is reduced by a fused Triton kernel before dask-cuDF combines partition
        scalars.

    Params:
        start_date (str): inclusive lower bound for l_shipdate.
        end_date (str): exclusive upper bound for l_shipdate.
        discount_low (float): inclusive lower bound for l_discount.
        discount_high (float): inclusive upper bound for l_discount.
        quantity_limit (float): exclusive upper bound for l_quantity.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    df_lineitem = tables["lineitem"][
        ["l_shipdate", "l_extendedprice", "l_discount", "l_quantity"]
    ]

    partials = df_lineitem.map_partitions(
        _process_partition,
        start_day,
        end_day,
        discount_low,
        discount_high,
        quantity_limit,
        meta=float,
    )

    return float(partials.sum().compute())
