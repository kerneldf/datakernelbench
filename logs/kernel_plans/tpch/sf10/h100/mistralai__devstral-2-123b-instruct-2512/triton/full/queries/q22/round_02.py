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
def _q22_fused_kernel(
    c_custkey_ptr, c_acctbal_ptr, cntrycode_ptr, in_mask_ptr, o_custkey_ptr,
    avg_val_ptr, out_cntry_ptr, out_numcust_ptr, out_totacctbal_ptr,
    n_cust, n_ord, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntrycode = tl.load(cntrycode_ptr + offs, mask=mask, other=0)
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=0)
    acctbal = tl.load(c_acctbal_ptr + offs, mask=mask, other=0.0)
    avg_val = tl.load(avg_val_ptr)

    # Compute average in first pass
    avg_keep = in_mask & (acctbal > 0.0)
    block_sum = tl.sum(tl.where(avg_keep, acctbal, 0.0))
    block_cnt = tl.sum(avg_keep.to(torch.int64))
    tl.atomic_add(tl.broadcast_to(avg_val_ptr, BLOCK_SIZE), block_sum)
    tl.atomic_add(tl.broadcast_to(avg_val_ptr + 1, BLOCK_SIZE), block_cnt)

    # Ensure operations are non-zero in kernel
    avg_val = block_sum / (block_cnt if block_cnt > 0 else 1)

    not_exists = 1
    custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    if custkey != 0:
        idx = tl.binary_search(o_custkey_ptr, custkey, n_ord)
        has_order = idx < n_ord
        not_exists = tl.where(has_order, 0, 1)

    keep = in_mask & (acctbal > avg_val) & (not_exists == 1)

    cntry = cntrycode[keep]
    values = acctbal[keep]

    group_id = tl.atomic_add(tl.broadcast_to(out_numcust_ptr, BLOCK_SIZE), cntry)
    tl.atomic_add(tl.broadcast_to(out_totacctbal_ptr, BLOCK_SIZE), values)

    tl.store(out_cntry_ptr + group_id, cntry, mask=mask)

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
def _q22_group_kernel(
    cntry_ptr, acct_ptr, flag_ptr, n_elements, n_groups, out_numcust_ptr, out_totacctbal_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntrycode = tl.load(cntry_ptr + offs, mask=mask, other=0)
    acctbal = tl.load(acct_ptr + offs, mask=mask, other=0.0)
    flag = tl.load(flag_ptr + offs, mask=mask, other=0)

    group_idx = tl.where((cntrycode >= 0) & (cntrycode < n_groups), cntrycode, -1)
    valid = flag & (group_idx >= 0)

    block_sum = tl.sum(tl.where(valid, acctbal, 0.0))
    block_cnt = tl.sum(valid.to(torch.int64))

    for i in range(BLOCK_SIZE):
        gidx = group_idx[i]
        if gidx >= 0:
            tl.atomic_add(out_numcust_ptr + gidx, block_cnt)
            tl.atomic_add(out_totacctbal_ptr + gidx, block_sum)
'''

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

def _launch_q22(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_cntrycode_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
    cntrycodes: tuple[int, ...],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_cust = c_acctbal.numel()
    n_ord = o_custkey_unique.numel()

    # Compute average on GPU in first kernel pass
    avg_info = torch.zeros(2, dtype=torch.float64, device=c_acctbal.device)
    out_cntry = torch.zeros(n_cust, dtype=torch.int32, device=cntrycode.device)
    out_numcust = torch.zeros(len(cntrycodes), dtype=torch.int64, device=c_acctbal.device)
    out_totacctbal = torch.zeros(len(cntrycodes), dtype=torch.float64, device=c_acctbal.device)

    grid = lambda meta: (triton.cdiv(n_cust, meta["BLOCK_SIZE"]),)
    _K._q22_fused_kernel[grid](
        c_custkey, c_acctbal, cntrycode, in_cntrycode_mask, o_custkey_unique,
        avg_info, out_cntry, out_numcust, out_totacctbal, n_cust, n_ord, n_cust,
    )

    # Collect final average
    avg_val = avg_info[0].item() / avg_info[1].item() if avg_info[1].item() else 0.0

    # Second pass for final filter and aggregation
    outer_mask = in_cntrycode_mask & (c_acctbal > avg_val)
    f_cntry = cntrycode[outer_mask]
    f_bal = c_acctbal[outer_mask]
    f_flag = (outer_mask & ~_exists_mask(c_custkey, o_custkey_unique, n_cust, n_ord))

    out_numcust.fill_(0)
    out_totacctbal.fill_(0)

    grid = lambda meta: (triton.cdiv(f_cntry.numel(), meta["BLOCK_SIZE"]),)
    _K._q22_group_kernel[grid](
        f_cntry, f_bal, f_flag, f_cntry.numel(), len(cntrycodes), out_numcust, out_totacctbal,
    )

    unique_codes = torch.arange(len(cntrycodes), dtype=torch.int32, device=cntrycode.device)
    order = torch.argsort(unique_codes)
    return unique_codes[order], out_numcust[order], out_totacctbal[order]

def _exists_mask(custkey: torch.Tensor, o_custkey_unique: torch.Tensor, n_cust: int, n_ord: int) -> torch.Tensor:
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    idx = torch.searchsorted(sorted_okeys, custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == custkey)
    return has_order

def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_cntrycode_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cntrycodes = (13, 31, 23, 29, 30, 18, 17)
    return _launch_q22(c_custkey, c_acctbal, cntrycode, in_cntrycode_mask, o_custkey_unique, cntrycodes)

def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
) -> cudf.DataFrame:
    """SQL: SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
    FROM (SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
          FROM customer
          WHERE substring(c_phone FROM 1 FOR 2) IN (...)
            AND c_acctbal > (SELECT avg(c_acctbal) FROM customer
                             WHERE c_acctbal > 0.00
                               AND substring(c_phone FROM 1 FOR 2) IN (...))
            AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)
         ) AS custsale
    GROUP BY cntrycode
    ORDER BY cntrycode;

    Description: TPC-H Q22 fused Triton pipeline. GPU: fused avg computation, two-pass filter (not exists handled via Triton), grouped aggregation. Faster via single fede-arex kernels + GPU accel of critical scan vs ref eager separate classes. Params: cntrycodes tuples of target country numeric codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)

    codes_t, numcust_t, totacctbal_t = _query_core(c_custkey_t, c_acctbal_t, cntrycode_t, in_mask_t, o_custkey_t)

    codes_cudf = cudf.Series(codes_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_t),
        "totacctbal": cudf.Series(totacctbal_t),
    })
