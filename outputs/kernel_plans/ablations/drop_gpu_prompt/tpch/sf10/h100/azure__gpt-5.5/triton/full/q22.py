import os
import tempfile
import importlib.util
import linecache
from typing import Any, Tuple

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _mark_orders_kernel(
    o_custkey_ptr,
    has_order_ptr,
    n_orders,
    max_key,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    key = tl.load(o_custkey_ptr + offs, mask=mask, other=-1)
    valid = mask & (key >= 0) & (key <= max_key)

    one_u8 = tl.full((BLOCK_SIZE,), 1, tl.uint8)
    tl.store(has_order_ptr + key, one_u8, mask=valid)


@triton.jit
def _avg_acctbal_kernel(
    c_acctbal_ptr,
    cntrycode_ptr,
    allowed_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=0)
    bal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)

    valid_code = mask & (cntry >= 0) & (cntry < 100)
    cntry_safe = tl.where(valid_code, cntry, 0)
    in_set = tl.load(allowed_ptr + cntry_safe, mask=valid_code, other=0) != 0

    keep = valid_code & in_set & (bal > 0.0)

    zero_f64 = tl.full((BLOCK_SIZE,), 0.0, tl.float64)
    one_f64 = tl.full((BLOCK_SIZE,), 1.0, tl.float64)

    sum_part = tl.sum(tl.where(keep, bal, zero_f64))
    cnt_part = tl.sum(tl.where(keep, one_f64, zero_f64))

    tl.atomic_add(out_ptr, sum_part)
    tl.atomic_add(out_ptr + 1, cnt_part)


@triton.jit
def _final_q22_kernel(
    c_custkey_ptr,
    c_acctbal_ptr,
    cntrycode_ptr,
    allowed_ptr,
    has_order_ptr,
    avg_out_ptr,
    count_out_ptr,
    sum_out_ptr,
    n_elements,
    max_key,
    BLOCK_SIZE: tl.constexpr,
):
    avg_sum = tl.load(avg_out_ptr)
    avg_count = tl.load(avg_out_ptr + 1)
    avg_val = avg_sum / avg_count

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=0)
    bal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)

    valid_code = mask & (cntry >= 0) & (cntry < 100)
    cntry_safe = tl.where(valid_code, cntry, 0)
    in_set = tl.load(allowed_ptr + cntry_safe, mask=valid_code, other=0) != 0

    pre = valid_code & in_set & (bal > avg_val)

    custkey = tl.load(c_custkey_ptr + offs, mask=pre, other=-1)
    key_valid = pre & (custkey >= 0) & (custkey <= max_key)
    custkey_safe = tl.where(key_valid, custkey, 0)

    has_order = tl.load(has_order_ptr + custkey_safe, mask=key_valid, other=1)
    keep = key_valid & (has_order == 0)

    one_i64 = tl.full((BLOCK_SIZE,), 1, tl.int64)
    tl.atomic_add(count_out_ptr + cntry_safe, one_i64, mask=keep)
    tl.atomic_add(sum_out_ptr + cntry_safe, bal, mask=keep)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q22_triton_")
    path = os.path.join(tmpdir, "_q22_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q22_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()
_BLOCK_SIZE = 1024


def _launch_mark_orders(
    o_custkey: torch.Tensor,
    has_order: torch.Tensor,
    max_custkey: int,
) -> None:
    """GPU/Triton: scatter order existence bits, replacing sort/searchsorted with O(N) marking."""
    n_orders = int(o_custkey.numel())
    if n_orders == 0:
        return
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._mark_orders_kernel[grid](
        o_custkey,
        has_order,
        n_orders,
        max_custkey,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=4,
    )


def _launch_avg(
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    allowed_codes: torch.Tensor,
) -> torch.Tensor:
    """GPU/Triton: one fused scan computes sum/count for the Q22 positive-balance average."""
    n_elements = int(c_acctbal.numel())
    out = torch.zeros(2, dtype=torch.float64, device=c_acctbal.device)
    if n_elements == 0:
        return out
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._avg_acctbal_kernel[grid](
        c_acctbal,
        cntrycode,
        allowed_codes,
        out,
        n_elements,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=4,
    )
    return out


def _launch_final(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    allowed_codes: torch.Tensor,
    has_order: torch.Tensor,
    avg_out: torch.Tensor,
    max_custkey: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GPU/Triton: fused outer filter, anti-existence lookup, and fixed 0..99 country aggregation."""
    n_elements = int(c_acctbal.numel())
    counts = torch.zeros(100, dtype=torch.int64, device=c_acctbal.device)
    sums = torch.zeros(100, dtype=torch.float64, device=c_acctbal.device)
    if n_elements == 0:
        return counts, sums
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._final_q22_kernel[grid](
        c_custkey,
        c_acctbal,
        cntrycode,
        allowed_codes,
        has_order,
        avg_out,
        counts,
        sums,
        n_elements,
        max_custkey,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=4,
    )
    return counts, sums


def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    allowed_codes: torch.Tensor,
    o_custkey: torch.Tensor,
    max_custkey: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/Triton core for TPC-H Q22.

    Runs three GPU kernels: mark customer keys appearing in orders, compute the positive-balance
    target-country average, then fuse the outer predicates with the anti-order lookup and aggregate
    into 100 fixed country-code bins. This avoids the reference sort/searchsorted/unique/scatter
    tensor pipeline and reduces temporary materialization on the memory-bound customer scan.
    """
    has_order = torch.zeros(max_custkey + 1, dtype=torch.uint8, device=c_custkey.device)
    _launch_mark_orders(o_custkey, has_order, max_custkey)
    avg_out = _launch_avg(c_acctbal, cntrycode, allowed_codes)
    return _launch_final(
        c_custkey,
        c_acctbal,
        cntrycode,
        allowed_codes,
        has_order,
        avg_out,
        max_custkey,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ("13", "31", "23", "29", "30", "18", "17"),
) -> cudf.DataFrame:
    """
    SQL: SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
         FROM (SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
               FROM customer
               WHERE substring(c_phone FROM 1 FOR 2) IN (...)
                 AND c_acctbal > (SELECT avg(c_acctbal) FROM customer
                                  WHERE c_acctbal > 0.00
                                    AND substring(c_phone FROM 1 FOR 2) IN (...))
                 AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)
              ) AS custsale
         GROUP BY cntrycode ORDER BY cntrycode;

    Description: TPC-H Q22 global sales opportunity query. cuDF performs the string extraction
                 of the two-character phone country code and final tiny result formatting.
                 The hot path runs in Triton: orders are converted to a dense existence bitmap,
                 the average subquery is reduced in one fused scan, and the outer filter plus
                 anti-order lookup plus aggregation are fused into a single customer scan.
                 This should be faster than the reference Torch plan because it avoids sorting
                 order keys and avoids materializing large boolean/filter/intermediate tensors.

    Params: cntrycodes (tuple[str, ...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    o_custkey_t = torch.as_tensor(df_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    codes_int = [int(c) for c in cntrycodes]
    allowed_host = [0] * 100
    for code in codes_int:
        if 0 <= code < 100:
            allowed_host[code] = 1
    allowed_codes_t = torch.tensor(
        allowed_host,
        dtype=torch.uint8,
        device=c_acctbal_t.device,
    )

    max_custkey = int(df_customer["c_custkey"].max())

    counts_t, sums_t = _query_core(
        c_custkey_t,
        c_acctbal_t,
        cntrycode_t,
        allowed_codes_t,
        o_custkey_t,
        max_custkey,
    )

    codes_t = torch.arange(100, device=c_acctbal_t.device, dtype=torch.int32)
    df_bins = cudf.DataFrame(
        {
            "code": cudf.Series(codes_t),
            "numcust": cudf.Series(counts_t),
            "totacctbal": cudf.Series(sums_t),
        }
    )
    df_bins = df_bins[df_bins["numcust"] > 0].sort_values("code").reset_index(drop=True)

    codes_cudf = df_bins["code"].astype("int32").astype("str").str.zfill(2)
    return cudf.DataFrame(
        {
            "cntrycode": codes_cudf,
            "numcust": df_bins["numcust"],
            "totacctbal": df_bins["totacctbal"],
        }
    )
