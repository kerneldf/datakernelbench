from __future__ import annotations

import importlib.util
import linecache
import os
import tempfile
from types import ModuleType
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q6_revenue_kernel(
    price_ptr,
    discount_ptr,
    quantity_ptr,
    shipdate_ptr,
    date_lo,
    date_hi,
    thresh_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    disc_lo = tl.load(thresh_ptr + 0)
    disc_hi = tl.load(thresh_ptr + 1)
    qty_hi = tl.load(thresh_ptr + 2)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=valid, other=date_hi)
    discount = tl.load(discount_ptr + offs, mask=valid, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=valid, other=qty_hi)

    keep = (
        valid
        & (shipdate >= date_lo)
        & (shipdate < date_hi)
        & (discount >= disc_lo)
        & (discount <= disc_hi)
        & (quantity < qty_hi)
    )

    # Conditional load avoids reading l_extendedprice for rejected rows.  Q6 has
    # low selectivity, so this saves HBM bandwidth while keeping the projection
    # and reduction in registers.
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    block_sum = tl.sum(price * discount, axis=0)
    tl.atomic_add(out_ptr, block_sum, sem="relaxed")
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q6_triton_")
    path = os.path.join(tmpdir, "_q6_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q6_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import specification for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()

_BLOCK_SIZE: int = 1024


def _launch_q6_revenue(
    l_shipdate_days: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    discount_lo: float,
    discount_hi: float,
    quantity_hi: float,
) -> torch.Tensor:
    """
    Launch the fused Triton GPU scan/reduce.

    cuDF is not used here; all filter predicates, the conditional price load,
    multiplication, per-program reduction, and global fp64 atomic accumulation run
    in one Triton GPU kernel.  This is faster than the eager Torch reference for
    this memory-bound scan because it avoids materializing boolean masks and
    filtered temporary arrays, and it skips l_extendedprice loads for rows failing
    the predicates.
    """
    n = int(l_extendedprice.numel())
    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    if n == 0:
        return out.squeeze(0)

    thresholds = torch.tensor(
        [discount_lo, discount_hi, quantity_hi],
        dtype=torch.float64,
        device=l_extendedprice.device,
    )

    grid = (triton.cdiv(n, _BLOCK_SIZE),)
    _K._q6_revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        l_quantity,
        l_shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        thresholds,
        out,
        n,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=4,
        num_stages=4,
    )
    return out.squeeze(0)


def _query_core(
    l_shipdate_days: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    discount_lo: float,
    discount_hi: float,
    quantity_hi: float,
) -> torch.Tensor:
    """
    Execute the Q6 hot path on the GPU with Triton.

    The reference Torch region builds a mask, gathers filtered columns, multiplies
    them, and then reduces.  This replacement performs the same predicates and
    fp64 sum in one fused Triton kernel, reducing HBM traffic and temporary
    allocation overhead.
    """
    return _launch_q6_revenue(
        l_shipdate_days=l_shipdate_days,
        l_discount=l_discount,
        l_quantity=l_quantity,
        l_extendedprice=l_extendedprice,
        shipdate_lo_days=shipdate_lo_days,
        shipdate_hi_days=shipdate_hi_days,
        discount_lo=discount_lo,
        discount_hi=discount_hi,
        quantity_hi=quantity_hi,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
    discount_lo: float = 0.05,
    discount_hi: float = 0.07,
    quantity_hi: float = 24.0,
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
        Computes TPC-H Q6 revenue.  cuDF is used only to access the lineitem
        columns and convert l_shipdate from datetime64[s] to int32 epoch days,
        matching the reference semantics.  The bulk filter/project/aggregate
        runs on the GPU in a single fused Triton kernel.  The query is
        memory-bound, so fusion is faster because it avoids Torch mask and gather
        temporaries, performs predicates in registers, conditionally loads
        l_extendedprice only for qualifying rows, and emits one fp64 scalar sum.

    Params:
        tables: Mapping containing the cuDF DataFrame named "lineitem".
        shipdate_lo: Inclusive lower bound ship date.
        shipdate_hi: Exclusive upper bound ship date.
        discount_lo: Inclusive lower bound discount.
        discount_hi: Inclusive upper bound discount.
        quantity_hi: Exclusive upper bound quantity.

    Returns:
        Revenue as a Python float, matching the reference return type.
    """
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )

    res = _query_core(
        l_shipdate_days=l_shipdate_days_t,
        l_discount=l_discount_t,
        l_quantity=l_quantity_t,
        l_extendedprice=l_extendedprice_t,
        shipdate_lo_days=shipdate_lo_days,
        shipdate_hi_days=shipdate_hi_days,
        discount_lo=discount_lo,
        discount_hi=discount_hi,
        quantity_hi=quantity_hi,
    )
    return float(res.item())
