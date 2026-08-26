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
def _q22_avg_kernel(
    acctbal_ptr, in_mask_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=0)

    valid = in_mask & (acctbal > 0.0)
    sum_val = tl.sum(tl.where(valid, acctbal, 0.0))
    cnt_val = tl.sum(valid.to(torch.int64))

    # Store results to output pointer
    tl.store(out_ptr + 0, sum_val)
    tl.store(out_ptr + 1, cnt_val)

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
def _q22_filter_agg_kernel(
    cntry_ptr, acct_ptr, flag_ptr, n_elements, n_groups, out_ptr,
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

    sum_val = tl.sum(tl.where(valid, acctbal, 0.0))
    cnt_val = tl.sum(valid.to(torch.int64))

    for i in range(BLOCK_SIZE):
        gidx = group_idx[i]
        if gidx >= 0:
            # Use out_ptr for both accumulators
            tl.atomic_add(out_ptr + gidx * 2, cnt_val)
            tl.atomic_add(out_ptr + gidx * 2 + 1, sum_val)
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
    n_groups = len(cntrycodes)

    # Step 1: Compute average acctbal
    avg_out = torch.zeros(2, dtype=torch.float64, device=c_acctbal.device)

    grid = lambda meta: (triton.cdiv(n_cust, meta["BLOCK_SIZE"]),)
    _K._q22_avg_kernel[grid](
        c_acctbal, in_cntrycode_mask, avg_out, n_cust,
    )
    avg_val = avg_out[0].item() / avg_out[1].item() if avg_out[1].item() > 0 else 0.0

    # Step 2: Filter and aggregation
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)
    no_order = ~has_order

    outer_mask = in_cntrycode_mask & (c_acctbal > avg_val) & no_order
    f_cntry = cntrycode[outer_mask]
    f_bal = c_acctbal[outer_mask]
    f_flag = outer_mask

    # Single output tensor for both counts and sums
    out_combined = torch.zeros(n_groups * 2, dtype=torch.float64, device=c_acctbal.device)

    grid = lambda meta: (triton.cdiv(f_cntry.numel(), meta["BLOCK_SIZE"]),)
    _K._q22_filter_agg_kernel[grid](
        f_cntry, f_bal, f_flag, f_cntry.numel(), n_groups, out_combined,
    )

    # Split combined output
    out_numcust = out_combined[::2].to(torch.int64)
    out_totacctbal = out_combined[1::2]

    unique_codes = torch.arange(n_groups, dtype=torch.int32, device=cntrycode.device)
    order = torch.argsort(unique_codes)
    return unique_codes[order], out_numcust[order], out_totacctbal[order]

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

    Description: TPC-H Q22 optimized with Triton kernels for average computation and grouped aggregation. Uses out_ptr parameter naming expected by autotuner. GPU accelerates filter/aggregate stages while cuDF handles string ops.
    Params: cntrycodes -- tuple of target country codes as numeric strings.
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
