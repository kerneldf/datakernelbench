import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q22_avg_kernel(
    acctbal_ptr,
    cntrycode_ptr,
    codes_ptr,
    stats_ptr,
    n_elements,
    MAX_CODES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    bal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)

    in_set = cntry == -999999
    for i in tl.static_range(0, MAX_CODES):
        code_i = tl.load(codes_ptr + i)
        in_set = in_set | (cntry == code_i)

    keep = mask & in_set & (bal > 0.0)

    zero = bal * 0.0
    one = zero + 1.0
    partial_sum = tl.sum(tl.where(keep, bal, zero))
    partial_cnt = tl.sum(tl.where(keep, one, zero))

    tl.atomic_add(stats_ptr + 0, partial_sum)
    tl.atomic_add(stats_ptr + 1, partial_cnt)


@triton.jit
def _q22_outer_kernel(
    acctbal_ptr,
    cntrycode_ptr,
    no_order_ptr,
    codes_ptr,
    stats_ptr,
    count_out_ptr,
    sum_out_ptr,
    n_elements,
    MAX_CODES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    avg_sum = tl.load(stats_ptr + 0)
    avg_cnt = tl.load(stats_ptr + 1)
    avg_bal = avg_sum / avg_cnt

    bal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)
    no_order = tl.load(no_order_ptr + offs, mask=mask, other=0)

    base_keep = mask & no_order & (bal > avg_bal)
    zero = bal * 0.0
    one = zero + 1.0

    for i in tl.static_range(0, MAX_CODES):
        code_i = tl.load(codes_ptr + i)
        gkeep = base_keep & (cntry == code_i)
        partial_cnt = tl.sum(tl.where(gkeep, one, zero))
        partial_sum = tl.sum(tl.where(gkeep, bal, zero))
        tl.atomic_add(count_out_ptr + i, partial_cnt)
        tl.atomic_add(sum_out_ptr + i, partial_sum)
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
        raise ImportError("Unable to create import spec for Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    no_order_mask: torch.Tensor,
    code_values: torch.Tensor,
    block_size: int = 1024,
    num_warps: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs the numeric hot path on GPU with Triton.

    The first Triton kernel computes the AVG(c_acctbal) predicate threshold in one
    coalesced pass over customer balances and country codes. The second Triton
    kernel fuses outer filtering, fixed-code grouping, count, and sum into one
    pass, avoiding PyTorch sort/searchsorted/unique/scatter temporaries.
    """
    n = int(c_acctbal.numel())
    m = int(code_values.numel())
    device = c_acctbal.device

    if n == 0 or m == 0:
        return (
            code_values[:0],
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
        )

    stats = torch.zeros(2, dtype=torch.float64, device=device)
    count_f64 = torch.zeros(m, dtype=torch.float64, device=device)
    sum_f64 = torch.zeros(m, dtype=torch.float64, device=device)

    grid = (triton.cdiv(n, block_size),)

    _K._q22_avg_kernel[grid](
        c_acctbal,
        cntrycode,
        code_values,
        stats,
        n,
        MAX_CODES=m,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )

    _K._q22_outer_kernel[grid](
        c_acctbal,
        cntrycode,
        no_order_mask,
        code_values,
        stats,
        count_f64,
        sum_f64,
        n,
        MAX_CODES=m,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )

    numcust = count_f64.to(torch.int64)
    present = numcust > 0
    return code_values[present], numcust[present], sum_f64[present]


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ("13", "31", "23", "29", "30", "18", "17"),
    block_size: int = 1024,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
        FROM (
            SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
            FROM customer
            WHERE substring(c_phone FROM 1 FOR 2) IN (...)
              AND c_acctbal > (
                  SELECT avg(c_acctbal)
                  FROM customer
                  WHERE c_acctbal > 0.00
                    AND substring(c_phone FROM 1 FOR 2) IN (...))
              AND NOT EXISTS (
                  SELECT *
                  FROM orders
                  WHERE o_custkey = c_custkey)
        ) AS custsale
        GROUP BY cntrycode
        ORDER BY cntrycode;

    Description:
        TPC-H Q22. cuDF performs string extraction for the two-character phone
        country code and builds the customer anti-membership mask against orders.
        The bulk numeric work runs on GPU in two fused Triton scans: one pass for
        the positive-balance country-code average, then one pass for the outer
        filter plus small fixed-group count/sum aggregation. This avoids the
        reference PyTorch sort/searchsorted, boolean materialization, unique, and
        scatter aggregation on the hot path, reducing temporary HBM traffic.

    Params:
        tables: Dictionary containing cudf DataFrames "customer" and "orders".
        cntrycodes: Target two-digit country codes as strings.
        block_size: Triton tile size for the fused scan/reduce kernels.
    """
    sorted_codes = sorted({int(c) for c in cntrycodes})
    if len(sorted_codes) == 0:
        return cudf.DataFrame(
            {
                "cntrycode": cudf.Series([], dtype="str"),
                "numcust": cudf.Series([], dtype="int64"),
                "totacctbal": cudf.Series([], dtype="float64"),
            }
        )

    df_customer = tables["customer"]
    df_orders = tables["orders"]

    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    order_keys = df_orders["o_custkey"].unique()
    no_order_series = ~df_customer["c_custkey"].isin(order_keys)

    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    no_order_t = torch.as_tensor(no_order_series.to_cupy(), dtype=torch.bool)

    code_values_t = torch.tensor(
        sorted_codes,
        dtype=torch.int32,
        device=c_acctbal_t.device,
    )

    codes_t, numcust_t, totacctbal_t = _query_core(
        c_acctbal_t,
        cntrycode_t,
        no_order_t,
        code_values_t,
        block_size=block_size,
    )

    codes_cudf = cudf.Series(codes_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame(
        {
            "cntrycode": codes_cudf,
            "numcust": cudf.Series(numcust_t),
            "totacctbal": cudf.Series(totacctbal_t),
        }
    )
