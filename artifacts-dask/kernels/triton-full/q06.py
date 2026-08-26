import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import torch
import cudf
import dask_cudf
import pandas as pd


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
    ship_day_ptr,
    price_ptr,
    discount_ptr,
    quantity_ptr,
    start_day,
    end_day,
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

    ship_day = tl.load(ship_day_ptr + offs, mask=in_bounds, other=end_day)
    discount = tl.load(discount_ptr + offs, mask=in_bounds, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=in_bounds, other=qty_hi)

    keep = (
        in_bounds
        & (ship_day >= start_day)
        & (ship_day < end_day)
        & (discount >= disc_lo)
        & (discount <= disc_hi)
        & (quantity < qty_hi)
    )

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    contrib = tl.where(keep, price * discount, 0.0)
    block_sum = tl.sum(contrib, axis=0)
    tl.atomic_add(out_ptr, block_sum, sem="relaxed")
'''


_KERNEL_MODULE = None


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


def _get_kernels() -> ModuleType:
    """
    Lazily load the on-disk Triton kernel module.

    This module-level state stores only compiled/JIT kernel handles, never query results
    or input-derived data, so repeated run_query calls recompute the full scan.
    """
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _query_core_main(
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
    GPU tensor core path.

    Runs a single fused Triton scan/reduction over one partition's Torch tensors:
    date, discount, and quantity predicates are evaluated in registers, price is
    conditionally loaded only for rows that pass, and each program atomically adds one
    FP64 block sum. This avoids the reference plan's multiple eager Torch mask/index
    temporaries and is targeted at the memory-bound TPC-H Q6 scan.
    """
    n_elements = int(l_extendedprice.numel())
    if n_elements == 0:
        return torch.zeros((), dtype=torch.float64, device=l_extendedprice.device)

    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    thresholds = torch.tensor(
        [discount_low, discount_high, quantity_limit],
        dtype=torch.float64,
        device=l_extendedprice.device,
    )

    grid = lambda meta: ((n_elements + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],)
    _get_kernels()._q6_revenue_kernel[grid](
        l_ship_day,
        l_extendedprice,
        l_discount,
        l_quantity,
        int(start_day),
        int(end_day),
        thresholds,
        out,
        n_elements,
    )
    return out.squeeze(0)


def _process_partition(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    discount_low: float,
    discount_high: float,
    quantity_limit: float,
) -> float:
    """
    Partition-local eager bridge.

    Runs inside dask-cuDF map_partitions on one cuDF partition. It normalizes the
    datetime64[s] shipdate column to int32 epoch days on GPU, exposes the needed cuDF
    columns as Torch tensors via CuPy without host copies, then calls the fused Triton
    tensor kernel for the filter/project/aggregate hot path.
    """
    l_ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    result = _query_core_main(
        torch.as_tensor(l_ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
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
        dask-cuDF orchestrates lazy column pruning and partition scheduling for the
        lineitem table. Each partition is handled by _process_partition, which converts
        only the required cuDF columns to GPU Torch tensors and normalizes shipdate to
        int32 epoch days. The hot path is a fused Triton kernel that performs all
        predicates, conditional price loading, projection, and FP64 reduction in one
        pass, reducing HBM traffic and eliminating the reference Torch mask/index
        temporaries. The small partition scalar partials are finally reduced by dask.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): input TPCH tables; uses tables["lineitem"].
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
