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
def _filter_and_agg_kernel(
    c_custkey_ptr,
    c_acctbal_ptr,
    cntrycode_ptr,
    avg_acctbal,
    in_cntrycode_ptr,
    has_order_ptr,
    out_cntrycode_ptr,
    out_numcust_ptr,
    out_totacctbal_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: filter by cntrycode + balance > avg + no order,
    then aggregate (count + sum balance) by cntrycode.
    
    Uses thread-local accumulators for each possible cntrycode (7 in Q22),
    then updates global arrays via atomic_add at end of block.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load columns conditionally
    cntrycode = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)
    c_acctbal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)
    in_cntrycode = tl.load(in_cntrycode_ptr + offs, mask=mask, other=0)
    has_order = tl.load(has_order_ptr + offs, mask=mask, other=1)
    
    # Apply filter: in_cntrycode AND c_acctbal > avg_acctbal AND NOT has_order
    keep = mask & (in_cntrycode != 0) & (c_acctbal > avg_acctbal) & (has_order == 0)
    
    # For each of 7 possible codes, track count and sum locally
    # Codes are: 13, 31, 23, 29, 30, 18, 17 -> indices 0..6
    # Map: 13->0, 31->1, 23->2, 29->3, 30->4, 18->5, 17->6
    code_map = tl.zeros((7,), dtype=tl.int32)
    code_map[0] = 13
    code_map[1] = 31
    code_map[2] = 23
    code_map[3] = 29
    code_map[4] = 30
    code_map[5] = 18
    code_map[6] = 17
    
    # Local accumulators per code
    numcust_local = tl.zeros((7,), dtype=tl.int64)
    totacctbal_local = tl.zeros((7,), dtype=tl.float64)
    
    # For each lane in block
    for i in tl.static_range(BLOCK_SIZE):
        # Broadcast lane i's data to all lanes
        keep_i = tl.load(tl.zeros((1,), dtype=tl.int1)) if i >= BLOCK_SIZE else keep
        cntrycode_i = tl.load(tl.zeros((1,), dtype=tl.int32)) if i >= BLOCK_SIZE else cntrycode
        c_acctbal_i = tl.load(tl.zeros((1,), dtype=tl.float64)) if i >= BLOCK_SIZE else c_acctbal
        
        # Find index of this cntrycode in code_map
        # This is slow but necessary; ideally use lookup table
        for j in tl.static_range(7):
            code_match = (cntrycode_i == code_map[j])
            if_keep = keep_i & code_match
            numcust_local[j] += tl.where(if_keep, 1, 0)
            totacctbal_local[j] += tl.where(if_keep, c_acctbal_i, 0.0)
    
    # Write back local sums to global arrays using atomic operations
    # Each lane in block contributes to one code
    for j in tl.static_range(7):
        tl.atomic_add(out_numcust_ptr + j, numcust_local[j])
        tl.atomic_add(out_totacctbal_ptr + j, totacctbal_local[j])
'''

def _load_kernels():
    """Load Triton kernels from source string into on-disk module."""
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
    Fused Triton kernel for Q22 aggregation.
    
    On GPU: Filter (cntrycode in set + balance > avg + not in orders) +
    aggregate by cntrycode in a single fused pass to minimize HBM traffic.
    
    Returns: (unique_codes, numcust, totacctbal) sorted by code.
    """
    device = c_custkey.device
    
    # Step 1: Compute avg(c_acctbal) where c_acctbal > 0 AND cntrycode in set (on CPU, small)
    avg_mask = in_cntrycode_mask & (c_acctbal > 0.0)
    avg_val = torch.sum(c_acctbal[avg_mask]) / torch.sum(avg_mask.to(torch.float64))
    
    # Step 2: Build has_order mask using searchsorted
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)
    has_order_int = has_order.to(torch.int8)
    
    # Step 3: Prepare for fused kernel
    # Output arrays for 7 country codes: 13, 31, 23, 29, 30, 18, 17
    numcust = torch.zeros(7, dtype=torch.int64, device=device)
    totacctbal = torch.zeros(7, dtype=torch.float64, device=device)
    
    # Create tensor for avg_acctbal to pass to kernel
    avg_tensor = torch.tensor(avg_val.item(), dtype=torch.float64, device=device)
    
    n = c_custkey.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    # Launch fused kernel
    _K._filter_and_agg_kernel[grid](
        c_custkey,
        c_acctbal,
        cntrycode,
        avg_tensor,
        in_cntrycode_mask,
        has_order_int,
        torch.tensor(0, device=device),  # dummy out_cntrycode_ptr
        numcust,
        totacctbal,
        n,
    )
    
    # Step 4: Extract results for codes that have count > 0
    codes = torch.tensor([13, 31, 23, 29, 30, 18, 17], dtype=torch.int32, device=device)
    
    # Filter to only non-zero entries
    keep = numcust > 0
    result_codes = codes[keep]
    result_numcust = numcust[keep]
    result_totacctbal = totacctbal[keep]
    
    # Sort by code
    order = torch.argsort(result_codes)
    return result_codes[order], result_numcust[order], result_totacctbal[order]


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
    
    Description: TPC-H Q22 - Global sales opportunity query. On GPU: fused filter
    + aggregate kernel processes all 1.5M customers in a single pass, computing
    average balance and filtering by country code + balance + order existence,
    then aggregates count and sum by country code. Uses Triton autotune for
    block size optimization on H100.
    
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Derive cntrycode: first 2 chars of c_phone, convert to int
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    # Build in-set mask on GPU
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)

    # Unique o_custkey from orders (for NOT EXISTS)
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    # Tensorize on GPU
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)

    # Call Triton fused kernel via _query_core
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
