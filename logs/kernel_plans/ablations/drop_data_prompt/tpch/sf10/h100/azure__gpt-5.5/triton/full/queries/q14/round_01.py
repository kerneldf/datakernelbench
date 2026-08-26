from __future__ import annotations

import importlib.util
import linecache
import math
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
def _promo_dense_lookup_kernel(
    price_ptr,
    discount_ptr,
    shipdate_ptr,
    partkey_ptr,
    promo_dense_ptr,
    date_lo,
    date_hi,
    min_partkey,
    map_len,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=in_bounds, other=date_hi)
    in_date = in_bounds & (shipdate >= date_lo) & (shipdate < date_hi)

    partkey = tl.load(partkey_ptr + offs, mask=in_date, other=min_partkey - 1)
    dense_idx = partkey - min_partkey
    joined = in_date & (dense_idx >= 0) & (dense_idx < map_len)

    promo_i8 = tl.load(promo_dense_ptr + dense_idx, mask=joined, other=0)
    price = tl.load(price_ptr + offs, mask=joined, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=joined, other=0.0)

    zero = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    revenue = tl.where(joined, price * (1.0 - discount), zero)
    promo_revenue = tl.where(joined & (promo_i8 != 0), revenue, zero)

    tl.atomic_add(out_ptr + 0, tl.sum(revenue))
    tl.atomic_add(out_ptr + 1, tl.sum(promo_revenue))


@triton.jit
def _promo_joined_kernel(
    price_ptr,
    discount_ptr,
    shipdate_ptr,
    promo_ptr,
    date_lo,
    date_hi,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=in_bounds, other=date_hi)
    keep = in_bounds & (shipdate >= date_lo) & (shipdate < date_hi)

    promo_i8 = tl.load(promo_ptr + offs, mask=keep, other=0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)

    zero = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    revenue = tl.where(keep, price * (1.0 - discount), zero)
    promo_revenue = tl.where(keep & (promo_i8 != 0), revenue, zero)

    tl.atomic_add(out_ptr + 0, tl.sum(revenue))
    tl.atomic_add(out_ptr + 1, tl.sum(promo_revenue))
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q14_triton_")
    path = os.path.join(tmpdir, "_q14_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q14_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _ratio_from_sums(out: torch.Tensor) -> torch.Tensor:
    """Compute the final scalar on GPU from two Triton-produced fp64 sums."""
    return 100.0 * out[1] / out[0]


def _empty_result(device: torch.device) -> torch.Tensor:
    """Return the same zero-denominator behavior as the reference tensor expression."""
    z = torch.zeros((), dtype=torch.float64, device=device)
    return 100.0 * z / z


def _launch_dense_lookup(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    l_partkey: torch.Tensor,
    p_type_is_promo_dense: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    min_partkey: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Run the hot path in one Triton pass over lineitem.

    The kernel filters ship dates, performs a dense partkey -> promo flag lookup,
    computes revenue in registers, and atomically reduces total and promo revenue.
    This avoids the large cuDF lineitem/part materialized join and eliminates
    PyTorch mask/revenue temporaries, which is faster for this memory-bound scan.
    """
    n = int(l_extendedprice.numel())
    if n == 0:
        return _empty_result(l_extendedprice.device)

    out = torch.zeros(2, dtype=torch.float64, device=l_extendedprice.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._promo_dense_lookup_kernel[grid](
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        l_partkey,
        p_type_is_promo_dense,
        shipdate_lo_days,
        shipdate_hi_days,
        min_partkey,
        int(p_type_is_promo_dense.numel()),
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return _ratio_from_sums(out)


def _launch_joined(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Run a fused Triton aggregate over an already joined table.

    This fallback preserves correctness for non-dense or non-unique part keys while
    still fusing filter, projection, CASE expression, and reduction into one GPU
    kernel instead of multiple eager PyTorch kernels and temporary tensors.
    """
    n = int(l_extendedprice.numel())
    if n == 0:
        return _empty_result(l_extendedprice.device)

    out = torch.zeros(2, dtype=torch.float64, device=l_extendedprice.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._promo_joined_kernel[grid](
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return _ratio_from_sums(out)


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Reference-compatible joined-table core implemented as a fused Triton kernel.

    Inputs are already joined by cuDF. Triton performs the memory-bound scan,
    date predicate, revenue projection, promotional CASE, and two fp64 reductions
    in one launch to reduce HBM traffic and avoid PyTorch temporary arrays.
    """
    return _launch_joined(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
    )


def _promo_flag_series(df_part: cudf.DataFrame) -> cudf.Series:
    """Build the SQL p_type LIKE 'PROMO%' flag in cuDF on the small part table."""
    return df_part["p_type"].str.startswith("PROMO").fillna(False).astype("int8")


def _dense_partkey_info(df_part: cudf.DataFrame) -> tuple[bool, int, int]:
    """
    Check on the small part table whether p_partkey can be used as a dense lookup.

    cuDF performs the reductions/unique count. If keys are unique and contiguous,
    the large lineitem/part join can be replaced by a Triton dense array lookup.
    """
    n_part = len(df_part)
    if n_part == 0:
        return False, 0, 0

    key_col = df_part["p_partkey"]
    min_key = int(key_col.min())
    max_key = int(key_col.max())
    unique_count = int(key_col.nunique())
    is_dense = unique_count == n_part and (max_key - min_key + 1) == n_part
    return is_dense, min_key, max_key


def _run_join_fallback(
    df_lineitem: cudf.DataFrame,
    df_part: cudf.DataFrame,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> float:
    """
    Correct fallback using cuDF for the relational join and Triton for aggregation.

    This path is used when part keys are not a unique contiguous key space, so a
    dense lookup would not exactly match SQL join semantics.
    """
    part_proj = cudf.DataFrame(
        {
            "p_partkey": df_part["p_partkey"],
            "p_type_is_promo": _promo_flag_series(df_part),
        }
    )

    line_proj = df_lineitem[["l_partkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    joined = line_proj.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    if len(joined) == 0:
        return float("nan")

    l_shipdate_days_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_type_is_promo_t = torch.as_tensor(
        joined["p_type_is_promo"].astype("int8").to_cupy(), dtype=torch.int8
    )

    res = _query_core(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return float(res.item())


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
    use_dense_part_lookup: bool = True,
) -> float:
    """
    SQL:
        SELECT
            100.00 * sum(
                CASE WHEN p_type LIKE 'PROMO%' THEN
                    l_extendedprice * (1 - l_discount)
                ELSE
                    0
                END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue
        FROM
            lineitem,
            part
        WHERE
            l_partkey = p_partkey
            AND l_shipdate >= date '1995-09-01'
            AND l_shipdate < CAST('1995-10-01' AS date);

    Description:
        Computes the percentage of revenue from promotional parts shipped in the
        requested date range. cuDF handles table access, date-day conversion, and
        the small part-table string predicate p_type LIKE 'PROMO%'. For normal
        TPC-H data, p_partkey is a unique contiguous key, so the implementation
        avoids materializing the large lineitem/part join: it sorts the small part
        flags into a dense lookup array and runs one fused Triton GPU kernel over
        lineitem. That kernel performs date filtering, dense promo lookup, revenue
        projection, CASE logic, and fp64 reductions in a single memory-bound pass,
        reducing HBM traffic and eliminating PyTorch mask/revenue temporaries.
        If the part key space is not dense and unique, cuDF performs the exact
        inner join and Triton still performs the fused aggregate over the joined
        rows.

    Params:
        tables (dict[str, cudf.DataFrame]): Contains "lineitem" and "part".
        shipdate_lo (str): Inclusive lower bound on l_shipdate.
        shipdate_hi (str): Exclusive upper bound on l_shipdate.
        use_dense_part_lookup (bool): Use the optimized dense partkey lookup when
            the part table key space is unique and contiguous; defaults to True.

    Returns:
        float: promo_revenue scalar, matching the reference query result.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    if len(df_lineitem) == 0 or len(df_part) == 0:
        return _run_join_fallback(df_lineitem, df_part, shipdate_lo_days, shipdate_hi_days)

    is_dense, min_partkey, _ = _dense_partkey_info(df_part)
    if not use_dense_part_lookup or not is_dense:
        return _run_join_fallback(df_lineitem, df_part, shipdate_lo_days, shipdate_hi_days)

    part_proj = cudf.DataFrame(
        {
            "p_partkey": df_part["p_partkey"],
            "p_type_is_promo": _promo_flag_series(df_part),
        }
    ).sort_values("p_partkey")

    p_type_is_promo_dense_t = torch.as_tensor(
        part_proj["p_type_is_promo"].to_cupy(), dtype=torch.int8
    )

    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy())
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)

    res = _launch_dense_lookup(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        l_partkey_t,
        p_type_is_promo_dense_t,
        shipdate_lo_days,
        shipdate_hi_days,
        min_partkey,
    )
    value = float(res.item())
    if math.isnan(value):
        return value
    return value
