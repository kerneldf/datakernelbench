import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
from typing import Tuple

_KERNEL_SOURCE = r"""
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
    reset_to_zero=["avg_out_ptr", "count_out_ptr"],
)
@triton.jit
def _q22_avg_kernel(
    acctbal_ptr, cntrycode_ptr, in_mask_ptr,
    avg_out_ptr, count_out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    cntrycode = tl.load(cntrycode_ptr + offs, mask=mask, other=0)
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=0)
    
    keep = mask & (in_mask > 0) & (acctbal > 0.0)
    count = tl.sum(tl.where(keep, 1, 0))
    sum_bal = tl.sum(tl.where(keep, acctbal, 0.0))
    
    tl.atomic_add(avg_out_ptr, sum_bal)
    tl.atomic_add(count_out_ptr, count)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["cust_count_out_ptr", "tot_bal_out_ptr"],
)
@triton.jit
def _q22_filter_group_kernel(
    c_custkey_ptr, c_acctbal_ptr, cntrycode_ptr, in_mask_ptr,
    sorted_okeys_ptr, n_okeys,
    avg_val_ptr, cust_count_out_ptr, tot_bal_out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    avg_val = tl.load(avg_val_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    c_custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=-1)
    acctbal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)
    cntrycode = tl.load(cntrycode_ptr + offs, mask=mask, other=0)
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=0)
    
    keep = mask & (in_mask > 0) & (acctbal > avg_val)
    
    # NOT EXISTS check using searchsorted
    has_order = tl.full((BLOCK_SIZE,), 0, dtype=tl.int32)
    
    # Only load and search where keep is True
    keep_vals = tl.where(keep, 1, 0)
    keep_sum = tl.sum(keep_vals)
    
    if keep_sum > 0:
        custkey = tl.load(c_custkey_ptr + offs, mask=keep, other=-1)
        lo = tl.full((BLOCK_SIZE,), 0, dtype=tl.int32)
        hi = tl.full((BLOCK_SIZE,), n_okeys, dtype=tl.int32)
        # Binary search (max 24 iterations for 15M keys)
        for _ in tl.static_range(24):
            mid = (lo + hi) // 2
            mid_val = tl.load(sorted_okeys_ptr + mid)
            lo = tl.where(custkey > mid_val, mid + 1, lo)
            hi = tl.where(custkey > mid_val, hi, mid)
        found = (lo < n_okeys) & (tl.load(sorted_okeys_ptr + lo) == custkey)
        has_order = tl.where(keep & found, 1, 0)
    
    final_keep = keep & (has_order == 0)
    final_keep_vals = tl.where(final_keep, 1, 0)
    final_sum = tl.sum(final_keep_vals)
    
    if final_sum > 0:
        cc = tl.load(cntrycode_ptr + offs, mask=final_keep, other=0)
        bal = tl.load(c_acctbal_ptr + offs, mask=final_keep, other=0.0)
        idx = cc - 13
        # Atomic add for each group - use scalar loop for correctness
        for i in tl.static_range(19):
            group_mask = final_keep & (idx == i + 13)
            group_mask_vals = tl.where(group_mask, 1, 0)
            group_count = tl.sum(group_mask_vals)
            if group_count > 0:
                tl.atomic_add(cust_count_out_ptr + i, group_count)
                group_bal = tl.sum(tl.where(group_mask, bal, 0.0))
                tl.atomic_add(tot_bal_out_ptr + i, group_bal)
"""

def _load_kernels():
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
    Description: TPC-H Q22 - Uses fused Triton kernels for the hot path (avg computation
                 and filter+anti-join+groupby), reducing HBM passes compared to the reference.
                 The two kernels perform: (1) compute avg of filtered acctbal, (2) filter by avg,
                 anti-join via binary search on sorted o_custkey, and group by cntrycode atomically.
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    dev = torch.device("cuda")
    
    # Prepare data
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)
    
    c_acctbal = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    c_custkey = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    cntrycode = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.int32)
    
    n_customer = c_acctbal.numel()
    
    # Step 1: Compute avg(c_acctbal) where acctbal > 0 and cntrycode in set
    avg_out = torch.zeros(1, dtype=torch.float64, device=dev)
    count_out = torch.zeros(1, dtype=torch.int64, device=dev)
    
    grid_avg = lambda meta: (triton.cdiv(n_customer, meta["BLOCK_SIZE"]),)
    _K._q22_avg_kernel[grid_avg](
        c_acctbal, cntrycode, in_mask,
        avg_out, count_out, n_customer,
    )
    
    avg_val = avg_out / count_out.to(torch.float64)
    
    # Step 2: Prepare sorted o_custkey for anti-join
    o_custkey_unique = torch.as_tensor(
        df_orders["o_custkey"].unique().to_cupy(), dtype=torch.int64
    )
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    n_okeys = sorted_okeys.numel()
    
    # Step 3: Filter, anti-join, and groupby in one kernel
    cust_count = torch.zeros(19, dtype=torch.int64, device=dev)
    tot_bal = torch.zeros(19, dtype=torch.float64, device=dev)
    
    grid_filter = lambda meta: (triton.cdiv(n_customer, meta["BLOCK_SIZE"]),)
    _K._q22_filter_group_kernel[grid_filter](
        c_custkey, c_acctbal, cntrycode, in_mask,
        sorted_okeys, n_okeys,
        avg_val, cust_count, tot_bal, n_customer,
    )
    
    # Step 4: Extract results for target codes in order
    codes_sorted = sorted(codes_int)
    codes_out = []
    numcust_out = []
    totacctbal_out = []
    
    for code in codes_sorted:
        idx = code - 13
        cnt = cust_count[idx].item()
        if cnt > 0:
            bal = tot_bal[idx].item()
            codes_out.append(code)
            numcust_out.append(cnt)
            totacctbal_out.append(bal)
        else:
            codes_out.append(code)
            numcust_out.append(0)
            totacctbal_out.append(0.0)
    
    codes_cudf = cudf.Series(codes_out).astype("int32").astype("str").str.zfill(2)
    
    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_out, dtype="int64"),
        "totacctbal": cudf.Series(totacctbal_out, dtype="float64"),
    })
