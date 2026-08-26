import os
import tempfile
import importlib.util
import linecache
import types
from typing import Callable

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q6_revenue_kernel(
    price_ptr,
    discount_ptr,
    quantity_ptr,
    shipdate_days_ptr,
    date_lo,
    date_hi,
    thresh_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    disc_lo = tl.load(thresh_ptr + 0)
    disc_hi = tl.load(thresh_ptr + 1)
    qty_hi = tl.load(thresh_ptr + 2)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_elements

    shipdate_days = tl.load(shipdate_days_ptr + offs, mask=in_bounds, other=date_hi)
    discount = tl.load(discount_ptr + offs, mask=in_bounds, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=in_bounds, other=qty_hi)

    keep = (
        in_bounds
        & (shipdate_days >= date_lo)
        & (shipdate_days < date_hi)
        & (discount >= disc_lo)
        & (discount <= disc_hi)
        & (quantity < qty_hi)
    )

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    contribution = tl.where(keep, price * discount, 0.0)
    block_sum = tl.sum(contribution)
    tl.atomic_add(out_ptr, block_sum, sem="relaxed")
'''


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to an on-disk Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q6_triton_")
    path = os.path.join(tmpdir, "_q6_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q6_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import specification for Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q6_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    discount_lo: float,
    discount_hi: float,
    quantity_hi: float,
) -> torch.Tensor:
    """
    Runs the hot filter-project-aggregate path in one fused Triton GPU kernel.

    The scan is memory-bound on H100: each row needs a few simple comparisons and one
    multiply-add contribution. Fusing predicates, conditional price load, projection, and
    block reduction avoids eager PyTorch boolean-mask temporaries and extra HBM passes.
    """
    n_elements = int(l_extendedprice.numel())
    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    if n_elements == 0:
        return out.squeeze(0)

    thresholds = torch.tensor(
        [discount_lo, discount_hi, quantity_hi],
        dtype=torch.float64,
        device=l_extendedprice.device,
    )

    grid: Callable[[dict], tuple[int]] = lambda meta: (
        triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
    )
    _K._q6_revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        l_quantity,
        l_shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        thresholds,
        out,
        n_elements,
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
    GPU-only Triton core for TPC-H Q6.

    This replaces the eager PyTorch mask/materialize/sum sequence with one fused Triton
    scan that reads predicate columns coalesced, conditionally reads extended price only
    for qualifying rows, and atomically accumulates one fp64 global revenue value.
    """
    return _launch_q6_revenue(
        l_extendedprice=l_extendedprice,
        l_discount=l_discount,
        l_quantity=l_quantity,
        l_shipdate_days=l_shipdate_days,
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
        SELECT sum(l_extendedprice * l_discount) AS revenue
        FROM lineitem
        WHERE l_shipdate >= CAST('1994-01-01' AS date)
          AND l_shipdate < CAST('1995-01-01' AS date)
          AND l_discount BETWEEN 0.05 AND 0.07
          AND l_quantity < 24;

    Description:
        Computes the TPC-H Q6 revenue aggregate. cuDF is used only for column access and
        conversion of l_shipdate to int32 epoch days, matching the reference semantics.
        The bulk scan/filter/project/aggregate runs in a fused Triton GPU kernel, which
        should be faster than eager PyTorch because it avoids materializing boolean masks
        and filtered columns and performs one memory-bound coalesced pass over the input.

    Params:
        tables (dict[str, cudf.DataFrame]): input tables; requires tables["lineitem"].
        shipdate_lo (str): inclusive lower bound ship date.
        shipdate_hi (str): exclusive upper bound ship date.
        discount_lo (float): inclusive lower bound discount.
        discount_hi (float): inclusive upper bound discount.
        quantity_hi (float): exclusive upper bound quantity.

    Returns:
        float: revenue = sum(l_extendedprice * l_discount) for qualifying rows.
    """
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(),
        dtype=torch.float64,
    )
    l_discount_t = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(),
        dtype=torch.float64,
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(),
        dtype=torch.float64,
    )
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    result = _query_core(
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
    return float(result.item())
