import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
from typing import Tuple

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
    reset_to_zero=["sum_out_ptr", "count_out_ptr"],
)
@triton.jit
def _q22_avg_kernel(
    c_acctbal_ptr,
    in_mask_ptr,
    sum_out_ptr,
    count_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute sum and count of c_acctbal where in_mask=True and c_acctbal > 0.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=False)
    c_acctbal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & in_mask & (c_acctbal > 0.0)
    
    val = tl.where(keep, c_acctbal, 0.0)
    tl.atomic_add(sum_out_ptr, tl.sum(val))
    tl.atomic_add(count_out_ptr, tl.sum(keep.to(tl.int64)))


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["numcust_ptr", "totacctbal_ptr"],
)
@triton.jit
def _q22_filter_agg_kernel(
    c_acctbal_ptr,
    cntrycode_ptr,
    avg_val,
    in_mask_ptr,
    has_order_ptr,
    numcust_ptr,
    totacctbal_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + group-by-sum kernel.
    Filter: in_mask AND c_acctbal > avg_val AND NOT has_order.
    Aggregate: scatter-add to group buckets (cntrycode 0-99).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=False)
    has_order = tl.load(has_order_ptr + offs, mask=mask, other=True)
    c_acctbal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)
    cntrycode = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)
    
    keep = mask & in_mask & (c_acctbal > avg_val) & ~has_order & (cntrycode >= 0)
    
    val = tl.where(keep, c_acctbal, 0.0)
    cnt = tl.where(keep, 1, 0)
    
    tl.atomic_add(numcust_ptr + cntrycode, cnt.to(tl.int64))
    tl.atomic_add(totacctbal_ptr + cntrycode, val)
'''


def _load_kernels():
    """Load Triton kernels from source string."""
    tmpdir = tempfile.mkdtemp(prefix="q22_triton_")
    path = os.path.join(tmpdir, "_q22_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q22_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_cntrycode_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    TPC-H Q22 core compute on GPU.
    
    Hot path optimizations:
    1. Fused avg computation: single pass to sum acctbal and count rows.
    2. NOT EXISTS via sorted searchsorted (same as reference).
    3. Fused filter + group-by-sum kernel: apply all predicates and scatter-add
       to group buckets in one pass, avoiding intermediate filtered arrays.
    4. Sort result by cntrycode and return.
    
    This reduces HBM traffic by eliminating intermediate filtered tensors and
    performing aggregation in one fused kernel pass.
    """
    device = c_custkey.device
    n = c_custkey.numel()
    
    # Step 1: Fused avg computation
    sum_avg = torch.zeros(1, dtype=torch.float64, device=device)
    count_avg = torch.zeros(1, dtype=torch.int64, device=device)
    
    grid_avg = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q22_avg_kernel[grid_avg](
        c_acctbal,
        in_cntrycode_mask,
        sum_avg,
        count_avg,
        n,
    )
    
    avg_val = sum_avg.item() / max(count_avg.item(), 1)
    
    # Step 2: NOT EXISTS (orders with o_custkey = c_custkey)
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)
    
    # Step 3: Fused filter + group-by-sum kernel
    # Allocate group buckets (cntrycode 0-99)
    numcust = torch.zeros(100, dtype=torch.int64, device=device)
    totacctbal = torch.zeros(100, dtype=torch.float64, device=device)
    
    grid_agg = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q22_filter_agg_kernel[grid_agg](
        c_acctbal,
        cntrycode,
        avg_val,
        in_cntrycode_mask,
        has_order,
        numcust,
        totacctbal,
        n,
    )
    
    # Step 4: Filter out unused codes and sort
    mask_active = numcust > 0
    active_codes = torch.arange(100, dtype=torch.int32, device=device)[mask_active]
    active_numcust = numcust[mask_active]
    active_totacctbal = totacctbal[mask_active]
    
    order = torch.argsort(active_codes)
    
    return (
        active_codes[order],
        active_numcust[order],
        active_totacctbal[order],
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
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
    Description: TPC-H Q22 - Global sales opportunity query. Identifies customers in
                 target country codes with above-average balances who have placed no orders,
                 grouped and aggregated by country code.
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Derive cntrycode: first 2 chars of c_phone, convert to int (codes are numeric strings)
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    # Build in-set mask on GPU
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)

    # Unique o_custkey from orders (for NOT EXISTS)
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)

    codes_t, numcust_t, totacctbal_t = _query_core(
        c_custkey_t, c_acctbal_t, cntrycode_t, in_mask_t, o_custkey_t
    )

    # Format cntrycode back to 2-char zero-padded string
    codes_cudf = cudf.Series(codes_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_t),
        "totacctbal": cudf.Series(totacctbal_t),
    })
