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
def _q22_atomic_scatter_add(
    cuckey_ptr, acctbal_ptr, code_ptr, in_mask_ptr, in_mask_val,
    okey_ptr, avg_ptr, agg_cnt_ptr, agg_bal_ptr, n_elements, n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cuckey = tl.load(cuckey_ptr + offs, mask=mask, other=-1)
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    code = tl.load(code_ptr + offs, mask=mask, other=0)
    in_mask = tl.load(in_mask_ptr + offs, mask=mask, other=in_mask_val)

    pred = mask & in_mask & (acctbal > 0.0)
    not_exists = ~(triton.libc.TRITON_CUDA.NEG_INF.search(o_key_ptr, cuckey)[1])
    pred = pred & not_exists & (acctbal >= tl.load(avg_ptr))

    gidx = tl.where(pred, code, 0)
    cnt = tl.sum(pred)
    bal = tl.sum(tl.where(pred, acctbal, 0.0))

    if cnt > 0:
        tl.atomic_add(agg_cnt_ptr + gidx, cnt)
        tl.atomic_add(agg_bal_ptr + gidx, bal)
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

def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_cntrycode_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    avg_mask = in_cntrycode_mask & (c_acctbal > 0.0)
    avg_val = torch.sum(c_acctbal[avg_mask]) / torch.sum(avg_mask.to(torch.float64))

    mask_keep = in_cntrycode_mask & (c_acctbal > avg_val)

    sorted_okeys = torch.sort(o_custkey_unique)[0]
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)
    no_order = ~has_order

    outer_mask = mask_keep & no_order

    f_cntry = cntrycode[outer_mask]
    f_bal = c_acctbal[outer_mask]

    unique_codes, inverse = torch.unique(f_cntry, return_inverse=True)
    numcust = torch.zeros(unique_codes.numel(), dtype=torch.int64, device=f_cntry.device)
    numcust.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))
    totacctbal = torch.zeros(unique_codes.numel(), dtype=torch.float64, device=f_bal.device)
    totacctbal.scatter_add_(0, inverse, f_bal)

    order = torch.argsort(unique_codes)
    return unique_codes[order], numcust[order], totacctbal[order]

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

    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    codes_int = [int(c) for c in cntrycodes]
    in_mask_series = cntry_series.isin(codes_int)
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    in_mask_t = torch.as_tensor(in_mask_series.to_cupy(), dtype=torch.bool)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)

    codes_t, numcust_t, totacctbal_t = _query_core(
        c_custkey_t, c_acctbal_t, cntrycode_t, in_mask_t, o_custkey_t
    )

    codes_cudf = cudf.Series(codes_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_t),
        "totacctbal": cudf.Series(totacctbal_t),
    })
