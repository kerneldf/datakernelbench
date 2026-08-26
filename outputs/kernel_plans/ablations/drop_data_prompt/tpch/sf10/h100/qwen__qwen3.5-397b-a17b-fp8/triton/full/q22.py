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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _compute_avg_kernel(
    acctbal_ptr,
    in_mask_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute sum and count of c_acctbal where in_mask & (acctbal > 0).
    out_ptr[0] = sum, out_ptr[1] = count. Fused filter + reduce in one pass.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=0)
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & in_mask & (acctbal > 0.0)
    
    sum_val = tl.sum(tl.where(keep, acctbal, 0.0))
    count_val = tl.sum(keep.to(tl.int64))
    
    tl.atomic_add(out_ptr, sum_val)
    tl.atomic_add(out_ptr + 1, count_val)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_count_ptr", "out_sum_ptr"],
)
@triton.jit
def _filter_and_aggregate_kernel(
    acctbal_ptr,
    cntrycode_ptr,
    in_mask_ptr,
    no_order_ptr,
    out_count_ptr,
    out_sum_ptr,
    avg_balance,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Filter customers and aggregate by country code in one fused kernel pass.
    Target codes (13,17,18,23,29,30,31) mapped to indices 0-6.
    Fused filter + group-by in one pass, avoiding intermediate tensors.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=0)
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    cntrycode = tl.load(cntrycode_ptr + offs, mask=mask, other=0)
    no_order = tl.load(no_order_ptr + offs, mask=mask, other=0)
    
    # Base filter (country in set, balance > avg, no orders)
    base_keep = mask & in_mask & (acctbal > avg_balance) & no_order
    
    # Manually unroll for 7 target country codes (sorted: 13,17,18,23,29,30,31)
    # Index 0: code 13
    keep_0 = base_keep & (cntrycode == 13)
    tl.atomic_add(out_count_ptr, tl.sum(keep_0.to(tl.int64)))
    tl.atomic_add(out_sum_ptr, tl.sum(tl.where(keep_0, acctbal, 0.0)))
    
    # Index 1: code 17
    keep_1 = base_keep & (cntrycode == 17)
    tl.atomic_add(out_count_ptr + 1, tl.sum(keep_1.to(tl.int64)))
    tl.atomic_add(out_sum_ptr + 1, tl.sum(tl.where(keep_1, acctbal, 0.0)))
    
    # Index 2: code 18
    keep_2 = base_keep & (cntrycode == 18)
    tl.atomic_add(out_count_ptr + 2, tl.sum(keep_2.to(tl.int64)))
    tl.atomic_add(out_sum_ptr + 2, tl.sum(tl.where(keep_2, acctbal, 0.0)))
    
    # Index 3: code 23
    keep_3 = base_keep & (cntrycode == 23)
    tl.atomic_add(out_count_ptr + 3, tl.sum(keep_3.to(tl.int64)))
    tl.atomic_add(out_sum_ptr + 3, tl.sum(tl.where(keep_3, acctbal, 0.0)))
    
    # Index 4: code 29
    keep_4 = base_keep & (cntrycode == 29)
    tl.atomic_add(out_count_ptr + 4, tl.sum(keep_4.to(tl.int64)))
    tl.atomic_add(out_sum_ptr + 4, tl.sum(tl.where(keep_4, acctbal, 0.0)))
    
    # Index 5: code 30
    keep_5 = base_keep & (cntrycode == 30)
    tl.atomic_add(out_count_ptr + 5, tl.sum(keep_5.to(tl.int64)))
    tl.atomic_add(out_sum_ptr + 5, tl.sum(tl.where(keep_5, acctbal, 0.0)))
    
    # Index 6: code 31
    keep_6 = base_keep & (cntrycode == 31)
    tl.atomic_add(out_count_ptr + 6, tl.sum(keep_6.to(tl.int64)))
    tl.atomic_add(out_sum_ptr + 6, tl.sum(tl.where(keep_6, acctbal, 0.0)))
'''


def _load_kernels():
    """Load Triton kernels from temp file (required for @triton.jit)."""
    tmpdir = tempfile.mkdtemp(prefix="q22_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q22_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _compute_average_balance(
    c_acctbal: torch.Tensor,
    in_mask: torch.Tensor,
) -> float:
    """
    Compute avg(c_acctbal) where in_mask & (c_acctbal > 0).
    Uses fused Triton kernel for single-pass filter + reduce.
    """
    n = c_acctbal.numel()
    out = torch.zeros(2, dtype=torch.float64, device=c_acctbal.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._compute_avg_kernel[grid](
        c_acctbal,
        in_mask,
        out,
        n,
    )
    sum_val = out[0].item()
    count_val = out[1].item()
    return sum_val / count_val if count_val > 0 else 0.0


def _filter_and_aggregate(
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_mask: torch.Tensor,
    no_order: torch.Tensor,
    avg_balance: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Filter customers and aggregate by country code in one fused kernel pass.
    Returns (numcust, totacctbal) for each target country (sorted by code).
    """
    n = c_acctbal.numel()
    n_targets = 7
    out_count = torch.zeros(n_targets, dtype=torch.int64, device=c_acctbal.device)
    out_sum = torch.zeros(n_targets, dtype=torch.float64, device=c_acctbal.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._filter_and_aggregate_kernel[grid](
        c_acctbal,
        cntrycode,
        in_mask,
        no_order,
        out_count,
        out_sum,
        avg_balance,
        n,
    )
    return out_count, out_sum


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
    
    GPU Acceleration: Two fused Triton kernel passes replace multiple eager tensor ops:
    1. _compute_avg_kernel: Single pass computes sum/count for avg (filter + reduce fused)
    2. _filter_and_aggregate_kernel: Single pass filters (country, balance, no-orders)
       and aggregates by country code (7 groups), avoiding intermediate tensors.
    
    Memory-bound optimization: Fusion reduces HBM traffic by loading each column once
    per kernel instead of multiple passes. Atomic aggregation to 7 fixed slots avoids
    scatter/gather overhead.
    
    Params:
        tables: dict with "customer" and "orders" cudf.DataFrames
        cntrycodes: tuple of 2-digit country code strings (default: 7 target codes)
    
    Returns:
        cudf.DataFrame with columns: cntrycode (str), numcust (int64), totacctbal (float64)
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Derive cntrycode: first 2 chars of c_phone, convert to int32
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    # Build in-set mask on GPU
    codes_int = sorted([int(c) for c in cntrycodes])  # Sorted: 13,17,18,23,29,30,31
    in_mask_series = cntry_series.isin(codes_int)

    # Unique o_custkey from orders (for NOT EXISTS check)
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    # Transfer to GPU tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)

    # Step 1: Compute average balance using fused Triton kernel
    avg_balance = _compute_average_balance(c_acctbal_t, in_mask_t)

    # Step 2: Check NOT EXISTS using searchsorted (host-side, efficient for sorted keys)
    sorted_okeys, _ = torch.sort(o_custkey_t)
    idx = torch.searchsorted(sorted_okeys, c_custkey_t)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey_t)
    no_order_t = ~has_order

    # Step 3: Filter and aggregate using fused Triton kernel
    numcust_t, totacctbal_t = _filter_and_aggregate(
        c_acctbal_t,
        cntrycode_t,
        in_mask_t,
        no_order_t,
        avg_balance,
    )

    # Format cntrycode back to 2-char zero-padded string (already sorted by codes_int)
    codes_cudf = cudf.Series(codes_int, dtype="int32").astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_t.cpu(), dtype="int64"),
        "totacctbal": cudf.Series(totacctbal_t.cpu(), dtype="float64"),
    })
