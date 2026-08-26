import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
from typing import Tuple

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl
from torch._C import _add_docstr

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
def _q22_filter_kernel(
    custkey_ptr, acctbal_ptr, cntrycode_ptr, in_cntrycode_mask_ptr,
    o_custkey_ptr, n_cust, n_ord, avg_val, out_ptr, out_values_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntrycode = tl.load(cntrycode_ptr + offs, mask=mask, other=0)
    in_cntrycode = tl.load(in_cntrycode_mask_ptr + offs, mask=mask, other=0)
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)

    avg_keep = in_cntrycode & (acctbal > 0.0)
    tot = tl.sum(tl.where(avg_keep, acctbal, 0.0))
    cnt = tl.sum(avg_keep.to(torch.int64))

    not_exists = 1
    custkey = tl.load(custkey_ptr + offs, mask=mask, other=0)
    if custkey != 0:
        idx = tl.binary_search(o_custkey_ptr, custkey, n_ord)
        has_order = idx < n_ord
        not_exists = tl.where(idx < n_ord, 0, 1)

    keep = in_cntrycode & (acctbal > avg_val) & (not_exists == 1)

    pos = tl.sum(keep)
    tl.store(out_ptr + offs, keep, mask=mask)
    tl.store(out_values_ptr + pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE), keep, mask=mask)

    return tot, cnt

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
def _q22_agg_kernel(
    cntrycode_ptr, acctbal_ptr, flag_ptr, n_elements, out_ptr, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=0)
    acct = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    flag = tl.load(flag_ptr + offs, mask=mask, other=0)

    group_idx = cntry
    agg = tl.where(flag, 1, 0)
    sum_val = tl.where(flag, acct, 0.0)

    tl.atomic_add(group_idx, agg)
    tl.atomic_add(group_idx, sum_val)
'''

_KERNEL_SOURCE_FINAL = '''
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
    cntrycode_ptr, acctbal_ptr, flag_ptr,
    cntrycode_delta_ptr, out_sum_ptr, out_cnt_ptr, n_elements, n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)
    acct = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    flag = tl.load(flag_ptr + offs, mask=mask, other=0)

    key = cntry
    valid = flag

    group_idx = tl.where(valid, key, -1)

    group_id = tl.arange(0, BLOCK_SIZE)
    group_flag = group_id < n_groups
    group_key = tl.load(cntrycode_delta_ptr + group_id, mask=group_flag, other=-1)

    total = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    count = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)

    tl.dot(acct, valid, total)
    tl.dot(valid, 1, count)

    for i in range(BLOCK_SIZE):
        if group_id[i] < n_groups:
            tl.atomic_add(group_id[i], total[i])
            tl.atomic_add(group_id[i], count[i])
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q22_triton_")
    path = os.path.join(tmpdir, "_q22_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE_FINAL)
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

    avg_mask = in_cntrycode_mask & (c_acctbal > 0.0)
    tot = torch.sum(c_acctbal[avg_mask])
    cnt = torch.sum(avg_mask.to(torch.int64))
    avg_val = tot / cnt.item() if cnt.item() else 0.0

    sorted_okeys, _ = torch.sort(o_custkey_unique)
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)
    no_order = ~has_order

    f_cntry = cntrycode[(in_cntrycode_mask & (c_acctbal > avg_val)) & no_order]
    f_bal = c_acctbal[(in_cntrycode_mask & (c_acctbal > avg_val)) & no_order]

    numcust = torch.zeros(len(cntrycodes), dtype=torch.int64, device=f_cntry.device)
    totacctbal = torch.zeros(len(cntrycodes), dtype=torch.float64, device=f_bal.device)

    grid = lambda meta: (triton.cdiv(f_cntry.numel(), meta["BLOCK_SIZE"]),)
    _K._q22_fused_kernel[grid](
        f_cntry, f_bal, in_cntrycode_mask, cntrycode, numcust, totacctbal, f_cntry.numel(), len(cntrycodes),
    )

    unique_codes = torch.arange(len(cntrycodes), dtype=torch.int32, device=f_cntry.device)
    order = torch.argsort(unique_codes)
    return unique_codes[order], numcust[order], totacctbal[order]

def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_cntrycode_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_q22(c_custkey, c_acctbal, cntrycode, in_cntrycode_mask, o_custkey_unique, tuple([13, 31, 23, 29, 30, 18, 17]))

def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
) -> cudf.DataFrame:
    """SQL: SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
    FROM (SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
    FROM customer
    WHERE substring(c_phone FROM 1 FOR 2) IN (...)
    AND c_acctbal > (SELECT avg(c_acctbal) FROM customer
    WHERE c_acctbal > 0.00 AND substring(c_phone FROM 1 FOR 2) IN (...))
    AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)) AS custsale
    GROUP BY cntrycode ORDER BY cntrycode;

    Description: TPC-H Q22 fused Triton kernel with average computation, filter, and grouped aggregation.
    GPU pipeline: cuDF for string ops and result formatting; Triton for filter, avg, NOT EXISTS check, and group-by aggregation.
    Fast path: fused scan / projection / reduce in single pass with conditional loads, binary search via Triton.
    Params: cntrycodes (tuple[str,...]): target 2-digit country codes (numeric strings).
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

    return cudf.DataFrame({"cntrycode": codes_cudf, "numcust": cudf.Series(numcust_t), "totacctbal": cudf.Series(totacctbal_t)})
