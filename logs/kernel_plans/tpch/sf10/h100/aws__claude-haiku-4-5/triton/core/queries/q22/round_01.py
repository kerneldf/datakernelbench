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
)
@triton.jit
def _q22_filter_kernel(
    c_custkey_ptr,
    c_acctbal_ptr,
    cntrycode_ptr,
    avg_val,
    in_mask_ptr,
    has_order_ptr,
    filtered_custkey_ptr,
    filtered_code_ptr,
    filtered_bal_ptr,
    out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter kernel: combine cntrycode membership, acctbal > avg, and NOT EXISTS predicates.
    Produces filtered tuples (cntrycode, c_acctbal) written to output buffers.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=False)
    has_order = tl.load(has_order_ptr + offs, mask=mask, other=True)
    c_acctbal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & in_mask & (c_acctbal > avg_val) & ~has_order
    
    c_custkey = tl.load(c_custkey_ptr + offs, mask=keep, other=0)
    cntrycode = tl.load(cntrycode_ptr + offs, mask=keep, other=0)
    c_acctbal_keep = tl.load(c_acctbal_ptr + offs, mask=keep, other=0.0)
    
    valid = tl.sum(keep.to(tl.int64))
    
    if valid > 0:
        out_idx_base = tl.atomic_add(out_count_ptr, valid)
        for i in range(BLOCK_SIZE):
            if i < BLOCK_SIZE:
                local_keep = keep[i] if i < BLOCK_SIZE else False
                if local_keep:
                    idx = out_idx_base + tl.sum(keep[:i].to(tl.int64))
                    tl.store(filtered_custkey_ptr + idx, c_custkey[i])
                    tl.store(filtered_code_ptr + idx, cntrycode[i])
                    tl.store(filtered_bal_ptr + idx, c_acctbal_keep[i])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [64, 128, 256, 512]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_unique_codes"],
    reset_to_zero=["numcust_ptr", "totacctbal_ptr"],
)
@triton.jit
def _q22_group_kernel(
    cntrycode_ptr,
    c_acctbal_ptr,
    numcust_ptr,
    totacctbal_ptr,
    n_filtered,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Group by cntrycode with scatter add.
    Assumes cntrycode values are small (0-99).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_filtered
    
    cntrycode = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)
    c_acctbal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)
    
    valid = mask & (cntrycode >= 0)
    
    tl.atomic_add(numcust_ptr + cntrycode, tl.where(valid, 1, 0).to(tl.int64))
    tl.atomic_add(totacctbal_ptr + cntrycode, tl.where(valid, c_acctbal, 0.0))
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
    
    Hot path:
    1. Compute avg(c_acctbal) where c_acctbal > 0 AND cntrycode in set (single pass).
    2. Build NOT EXISTS predicate via sorted searchsorted on unique o_custkey.
    3. Fused filter kernel: apply all three predicates (cntrycode, acctbal > avg, NOT EXISTS)
       in one pass, output filtered rows.
    4. Group by cntrycode using scatter-add atomics.
    5. Sort by cntrycode and return.
    
    This reduces HBM traffic by fusing filter predicates and reducing intermediate temporaries.
    """
    device = c_custkey.device
    
    # Step 1: avg(c_acctbal) where c_acctbal > 0 AND cntrycode in set
    avg_mask = in_cntrycode_mask & (c_acctbal > 0.0)
    avg_val = torch.sum(c_acctbal[avg_mask]) / torch.sum(avg_mask.to(torch.float64))
    
    # Step 2: NOT EXISTS (orders with o_custkey = c_custkey)
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)
    
    # Step 3: Fused filter kernel
    # Allocate output buffers for filtered rows
    n = c_custkey.numel()
    max_output = n  # worst case: all rows pass
    
    filtered_custkey = torch.zeros(max_output, dtype=torch.int64, device=device)
    filtered_code = torch.zeros(max_output, dtype=torch.int32, device=device)
    filtered_bal = torch.zeros(max_output, dtype=torch.float64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    
    grid_filter = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q22_filter_kernel[grid_filter](
        c_custkey,
        c_acctbal,
        cntrycode,
        avg_val.item(),
        in_cntrycode_mask,
        has_order,
        filtered_custkey,
        filtered_code,
        filtered_bal,
        out_count,
        n,
    )
    
    n_filtered = out_count.item()
    if n_filtered == 0:
        # No rows pass the filter: return empty result
        return (
            torch.tensor([], dtype=torch.int32, device=device),
            torch.tensor([], dtype=torch.int64, device=device),
            torch.tensor([], dtype=torch.float64, device=device),
        )
    
    # Trim output buffers to actual count
    filtered_code = filtered_code[:n_filtered]
    filtered_bal = filtered_bal[:n_filtered]
    
    # Step 4: Group by cntrycode using scatter-add
    # Assume cntrycode values 0-99 (2-digit codes)
    numcust = torch.zeros(100, dtype=torch.int64, device=device)
    totacctbal = torch.zeros(100, dtype=torch.float64, device=device)
    
    grid_group = lambda meta: (triton.cdiv(n_filtered, meta["BLOCK_SIZE"]),)
    _K._q22_group_kernel[grid_group](
        filtered_code,
        filtered_bal,
        numcust,
        totacctbal,
        n_filtered,
    )
    
    # Step 5: Filter out unused codes and sort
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
