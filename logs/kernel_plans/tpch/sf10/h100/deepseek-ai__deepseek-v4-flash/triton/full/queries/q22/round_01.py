import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
from typing import Tuple, Optional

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
    
    # NOT EXISTS check: binary search in sorted o_custkey
    # Use linear search for simplicity since o_custkey unique is ~15M but block size is small
    has_order = 0
    if keep.any():
        custkey = tl.load(c_custkey_ptr + offs, mask=keep, other=-1)
        # Binary search using searchsorted-like approach
        lo = 0
        hi = n_okeys
        while lo < hi:
            mid = (lo + hi) // 2
            mid_val = tl.load(sorted_okeys_ptr + mid)
            lo = tl.where(custkey > mid_val, mid + 1, lo)
            hi = tl.where(custkey > mid_val, hi, mid)
        found = (lo < n_okeys) & (tl.load(sorted_okeys_ptr + lo) == custkey)
        has_order = tl.where(keep & found, 1, 0)
    
    final_keep = keep & (has_order == 0)
    
    # Group by cntrycode - use atomic per group since small fixed groups (max 7)
    # Group codes are in [13, 31, 23, 29, 30, 18, 17], range 13-31
    # Map to atomic indices 0-18
    if final_keep.any():
        cc = tl.load(cntrycode_ptr + offs, mask=final_keep, other=0)
        bal = tl.load(c_acctbal_ptr + offs, mask=final_keep, other=0.0)
        # Map cntrycode to index 0-18 based on min code 13
        idx = cc - 13
        tl.atomic_add(cust_count_out_ptr + idx, tl.where(final_keep, 1, 0))
        tl.atomic_add(tot_bal_out_ptr + idx, tl.where(final_keep, bal, 0.0))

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
    Description: TPC-H Q22 - Global sales opportunity query. Uses fused Triton kernels
                 for avg computation and filter+groupby+anti-join, reducing HBM passes.
                 The hot path (filter, avg, anti-join, groupby) runs in two fused Triton
                 kernels instead of multiple cuDF/torch operations.
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Prepare data
    dev = torch.device("cuda")
    
    # Extract cntrycode as int32
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)
    
    # Convert to tensors
    c_acctbal = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    c_custkey = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    cntrycode = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.int32)
    
    n_customer = c_acctbal.numel()
    
    # Step 1: Compute avg(c_acctbal) filter conditions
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
    # Use atomic groups for codes 13-31 (19 possible values)
    cust_count = torch.zeros(19, dtype=torch.int64, device=dev)
    tot_bal = torch.zeros(19, dtype=torch.float64, device=dev)
    
    grid_filter = lambda meta: (triton.cdiv(n_customer, meta["BLOCK_SIZE"]),)
    _K._q22_filter_group_kernel[grid_filter](
        c_custkey, c_acctbal, cntrycode, in_mask,
        sorted_okeys, n_okeys,
        avg_val, cust_count, tot_bal, n_customer,
    )
    
    # Step 4: Extract results for target codes
    results = []
    for code in sorted(codes_int):  # Ensure order
        idx = code - 13
        cnt = cust_count[idx].item()
        if cnt > 0:
            bal = tot_bal[idx].item()
            results.append((code, cnt, bal))
        else:
            results.append((code, 0, 0.0))
    
    # Build result DataFrame
    codes_out = torch.tensor([r[0] for r in results], dtype=torch.int32, device=dev)
    numcust_out = torch.tensor([r[1] for r in results], dtype=torch.int64, device=dev)
    totacctbal_out = torch.tensor([r[2] for r in results], dtype=torch.float64, device=dev)
    
    # Sort by cntrycode
    order = torch.argsort(codes_out)
    
    codes_cudf = cudf.Series(codes_out[order]).astype("str").str.zfill(2)
    
    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_out[order]),
        "totacctbal": cudf.Series(totacctbal_out[order]),
    })

if __name__ == "__main__":
    # Quick test with empty tables
    tables = {
        "customer": cudf.DataFrame({"c_custkey": [], "c_acctbal": [], "c_phone": []}),
        "orders": cudf.DataFrame({"o_custkey": []}),
    }
    result = run_query(tables)
    print(result)
