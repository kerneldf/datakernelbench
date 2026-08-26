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
    
    if count > 0:
        tl.atomic_add(avg_out_ptr, sum_bal)
        tl.atomic_add(count_out_ptr, count)

@triton.jit
def _q22_filter_group_kernel(
    c_acctbal_ptr, cntrycode_ptr, in_mask_ptr,
    no_order_ptr,
    avg_val_ptr, cust_count_out_ptr, tot_bal_out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    avg_val = tl.load(avg_val_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    acctbal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)
    cntrycode = tl.load(cntrycode_ptr + offs, mask=mask, other=0)
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=0)
    no_order = tl.load(no_order_ptr + offs, mask=mask, other=0)
    
    keep = mask & (in_mask > 0) & (acctbal > avg_val) & (no_order > 0)
    
    if tl.sum(tl.where(keep, 1, 0)) > 0:
        cc = tl.load(cntrycode_ptr + offs, mask=keep, other=0)
        bal = tl.load(c_acctbal_ptr + offs, mask=keep, other=0.0)
        idx = cc - 13
        for i in tl.static_range(19):
            group_mask = keep & (idx == i + 13)
            gc = tl.sum(tl.where(group_mask, 1, 0))
            if gc > 0:
                tl.atomic_add(cust_count_out_ptr + i, gc)
                gb = tl.sum(tl.where(group_mask, bal, 0.0))
                tl.atomic_add(tot_bal_out_ptr + i, gb)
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
    Description: TPC-H Q22 - Uses fused Triton kernels for avg computation and filter+groupby.
                 The anti-join is computed on the host via searchsorted for correctness,
                 then a fused Triton kernel applies the remaining filter and groupby atomically.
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
    BLOCK_SIZE = 4096
    
    # Step 1: Compute avg(c_acctbal) where acctbal > 0 and cntrycode in set
    avg_out = torch.zeros(1, dtype=torch.float64, device=dev)
    count_out = torch.zeros(1, dtype=torch.int64, device=dev)
    
    grid_avg = lambda meta: (triton.cdiv(n_customer, meta["BLOCK_SIZE"]),)
    _K._q22_avg_kernel[grid_avg](
        c_acctbal, cntrycode, in_mask,
        avg_out, count_out, n_customer,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    avg_val = avg_out / count_out.to(torch.float64)
    
    # Step 2: Compute NOT EXISTS (anti-join) using torch searchsorted
    o_custkey_unique = torch.as_tensor(
        df_orders["o_custkey"].unique().to_cupy(), dtype=torch.int64
    )
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)
    no_order = (~has_order).to(torch.int32)
    
    # Step 3: Filter and groupby in a single Triton kernel
    cust_count = torch.zeros(19, dtype=torch.int64, device=dev)
    tot_bal = torch.zeros(19, dtype=torch.float64, device=dev)
    
    grid_filter = lambda meta: (triton.cdiv(n_customer, meta["BLOCK_SIZE"]),)
    _K._q22_filter_group_kernel[grid_filter](
        c_acctbal, cntrycode, in_mask,
        no_order,
        avg_val, cust_count, tot_bal, n_customer,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    # Step 4: Extract results for target codes in order
    codes_sorted = sorted(codes_int)
    codes_out = []
    numcust_out = []
    totacctbal_out = []
    
    for code in codes_sorted:
        idx = code - 13
        cnt = cust_count[idx].item()
        bal = tot_bal[idx].item()
        codes_out.append(code)
        numcust_out.append(cnt)
        totacctbal_out.append(bal)
    
    codes_cudf = cudf.Series(codes_out).astype("int32").astype("str").str.zfill(2)
    
    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_out, dtype="int64"),
        "totacctbal": cudf.Series(totacctbal_out, dtype="float64"),
    })
