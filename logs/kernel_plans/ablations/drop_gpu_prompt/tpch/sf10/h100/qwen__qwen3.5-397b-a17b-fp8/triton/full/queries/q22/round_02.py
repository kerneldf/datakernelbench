import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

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
    reset_to_zero=["out_sum_ptr", "out_count_ptr"],
)
@triton.jit
def _compute_avg_kernel(
    acctbal_ptr,
    bin_indices_ptr,
    out_sum_ptr,
    out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    bin_idx = tl.load(bin_indices_ptr + offs, mask=mask, other=-1)
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    
    # Filter: in target set (bin_idx >= 0) AND acctbal > 0
    valid = (bin_idx >= 0) & (acctbal > 0.0)
    
    tl.atomic_add(out_sum_ptr, tl.sum(tl.where(valid, acctbal, 0.0)))
    tl.atomic_add(out_count_ptr, tl.sum(valid.to(tl.int64)))

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_counts_ptr", "out_sums_ptr"],
)
@triton.jit
def _aggregate_kernel(
    acctbal_ptr,
    bin_indices_ptr,
    no_order_ptr,
    avg_val,
    out_counts_ptr,
    out_sums_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    bin_idx = tl.load(bin_indices_ptr + offs, mask=mask, other=-1)
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    no_order = tl.load(no_order_ptr + offs, mask=mask, other=False)
    
    # Filter: in target set, acctbal > avg, no order
    valid = (bin_idx >= 0) & (acctbal > avg_val) & no_order
    
    # Ensure bin_idx is non-negative for pointer arithmetic on invalid lanes
    safe_bin_idx = tl.where(valid, bin_idx, 0)
    
    counts_ptr = out_counts_ptr + safe_bin_idx
    sums_ptr = out_sums_ptr + safe_bin_idx
    
    tl.atomic_add(counts_ptr, 1, mask=valid)
    tl.atomic_add(sums_ptr, acctbal, mask=valid)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q22_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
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
    Description: TPC-H Q22. Uses fused Triton kernels for average calculation and 
                 filter+aggregate pass. Reduces HBM traffic compared to multiple 
                 eager torch passes by scanning customer table twice with 
                 coalesced access and on-the-fly filtering.
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # 1. Prepare cntrycode (int32) and bin mapping
    # Extract first 2 chars of c_phone and convert to int
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    
    target_codes_int = [int(c) for c in cntrycodes]
    # Map code -> bin index (0..6)
    # Max code is 99.
    code_to_bin = torch.full((100,), -1, dtype=torch.int32, device=cntrycode_t.device)
    for i, c in enumerate(target_codes_int):
        code_to_bin[c] = i
    
    bin_indices = code_to_bin[cntrycode_t]
    
    # 2. Prepare no_order mask (PyTorch searchsorted)
    # This is efficient enough in PyTorch; moving to Triton adds complexity for little gain
    o_custkey_unique_series = df_orders["o_custkey"].unique()
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)
    sorted_okeys, _ = torch.sort(o_custkey_t)
    
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    idx = torch.searchsorted(sorted_okeys, c_custkey_t)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey_t)
    no_order_t = ~has_order
    
    # 3. Prepare acctbal
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    n = c_acctbal_t.numel()
    
    # 4. Kernel 1: Compute Avg
    out_sum = torch.zeros(1, dtype=torch.float64, device=cntrycode_t.device)
    out_count = torch.zeros(1, dtype=torch.int64, device=cntrycode_t.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._compute_avg_kernel[grid](
        c_acctbal_t, bin_indices, out_sum, out_count, n,
    )
    
    avg_val = out_sum.item() / out_count.item() if out_count.item() > 0 else 0.0
    
    # 5. Kernel 2: Aggregate
    num_bins = len(target_codes_int)
    out_counts = torch.zeros(num_bins, dtype=torch.int64, device=cntrycode_t.device)
    out_sums = torch.zeros(num_bins, dtype=torch.float64, device=cntrycode_t.device)
    
    _K._aggregate_kernel[grid](
        c_acctbal_t, bin_indices, no_order_t, avg_val, out_counts, out_sums, n,
    )
    
    # 6. Postprocess
    # Map bin index back to country code
    codes_arr = torch.tensor(target_codes_int, dtype=torch.int32, device=cntrycode_t.device)
    # Filter bins with count > 0
    valid_bins = out_counts > 0
    
    res_codes = codes_arr[valid_bins]
    res_counts = out_counts[valid_bins]
    res_sums = out_sums[valid_bins]
    
    # Sort by country code
    order = torch.argsort(res_codes)
    res_codes = res_codes[order]
    res_counts = res_counts[order]
    res_sums = res_sums[order]
    
    # Format output
    codes_cudf = cudf.Series(res_codes.cpu().numpy()).astype("str").str.zfill(2)
    
    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(res_counts.cpu().numpy()),
        "totacctbal": cudf.Series(res_sums.cpu().numpy()),
    })
