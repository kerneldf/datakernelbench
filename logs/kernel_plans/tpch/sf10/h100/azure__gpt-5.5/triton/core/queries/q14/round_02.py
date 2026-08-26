import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q14_scan_kernel(
    price_ptr,
    discount_ptr,
    shipdate_ptr,
    promo_flag_ptr,
    total_partials_ptr,
    promo_partials_ptr,
    date_lo,
    date_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=in_bounds, other=date_hi)
    keep = in_bounds & (shipdate >= date_lo) & (shipdate < date_hi)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    promo_flag = tl.load(promo_flag_ptr + offs, mask=keep, other=0)

    revenue = tl.where(keep, price * (1.0 - discount), 0.0)
    promo_revenue = tl.where(promo_flag, revenue, 0.0)

    tl.store(total_partials_ptr + pid, tl.sum(revenue))
    tl.store(promo_partials_ptr + pid, tl.sum(promo_revenue))


@triton.jit
def _q14_finalize_kernel(
    total_partials_ptr,
    promo_partials_ptr,
    out_ptr,
    n_blocks,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_blocks

    total_vals = tl.load(total_partials_ptr + offs, mask=mask, other=0.0)
    promo_vals = tl.load(promo_partials_ptr + offs, mask=mask, other=0.0)

    total = tl.sum(total_vals)
    promo = tl.sum(promo_vals)
    tl.store(out_ptr, (100.0 * promo) / total)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to disk and import them so Triton JIT sees real source files."""
    tmpdir = tempfile.mkdtemp(prefix="q14_triton_")
    path = os.path.join(tmpdir, "_q14_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q14_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _next_power_of_2(x: int) -> int:
    """Return the next power of two used as the Triton final-reduction tile size."""
    return 1 << max(0, x - 1).bit_length()


def _launch_q14(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    block_size: int = 4096,
) -> torch.Tensor:
    """
    Run Q14 numeric aggregation on GPU with Triton.

    cuDF has already performed the join in run_query. This launcher executes the
    memory-bound tensor hot path as one fused Triton scan for date filter, revenue
    projection, CASE expression, and per-block FP64 reductions, followed by one tiny
    Triton final reduction. Conditional loads avoid reading price/discount/promo for
    rows outside the date window, and fusion avoids PyTorch mask/revenue temporaries.
    """
    n = l_extendedprice.numel()
    n_blocks = triton.cdiv(n, block_size) if n > 0 else 0

    partial_cols = max(n_blocks, 1)
    partials = torch.empty((2, partial_cols), dtype=torch.float64, device=l_extendedprice.device)
    out = torch.empty((), dtype=torch.float64, device=l_extendedprice.device)

    if n_blocks > 0:
        _K._q14_scan_kernel[(n_blocks,)](
            l_extendedprice,
            l_discount,
            l_shipdate_days,
            p_type_is_promo,
            partials[0],
            partials[1],
            shipdate_lo_days,
            shipdate_hi_days,
            n,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )

    final_block = _next_power_of_2(max(n_blocks, 1))
    _K._q14_finalize_kernel[(1,)](
        partials[0],
        partials[1],
        out,
        n_blocks,
        BLOCK_SIZE=final_block,
        num_warps=8,
    )
    return out


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    GPU tensor core for TPC-H Q14.

    Inputs are 1D GPU tensors prepared by run_query after the cuDF join. The hot path
    runs in Triton rather than eager PyTorch, replacing separate mask construction,
    full-column revenue materialization, masked gathers, and reductions with a fused
    scan/reduce tailored for this low-selectivity, memory-bandwidth-bound workload.
    """
    return _launch_q14(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL: SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue FROM lineitem, part WHERE l_partkey = p_partkey AND l_shipdate >= date '1995-09-01' AND l_shipdate < CAST('1995-10-01' AS date);
    Description: Computes the percentage of revenue from promotional parts shipped in a given month.
    Params:
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Precompute promo flag on part side before join
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    l_shipdate_days_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_type_is_promo_t = torch.as_tensor(joined["p_type_is_promo"].astype("bool").to_cupy())

    res = _query_core(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return float(res.item())
