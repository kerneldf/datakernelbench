import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _avg_kernel(
    acctbal_ptr, cntrycode_ptr, codes_ptr, n_codes,
    sum_ptr, cnt_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    bal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    cc = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)
    in_set = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for i in tl.static_range(0, 16):
        valid = i < n_codes
        code_i = tl.load(codes_ptr + i, mask=valid, other=-1)
        in_set = in_set | (cc == code_i)
    keep = mask & in_set & (bal > 0.0)
    s = tl.sum(tl.where(keep, bal, 0.0))
    c = tl.sum(tl.where(keep, 1, 0).to(tl.int64))
    tl.atomic_add(sum_ptr, s)
    tl.atomic_add(cnt_ptr, c)


@triton.jit
def _outer_kernel(
    custkey_ptr, acctbal_ptr, cntrycode_ptr,
    codes_ptr, n_codes,
    sorted_ok_ptr, n_orders, log2_n,
    avg_ptr,
    numcust_ptr, totbal_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    avg_val = tl.load(avg_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    bal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    cc = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)

    grp = tl.full([BLOCK_SIZE], -1, dtype=tl.int32)
    for i in tl.static_range(0, 16):
        valid = i < n_codes
        code_i = tl.load(codes_ptr + i, mask=valid, other=-1)
        match = valid & (cc == code_i)
        grp = tl.where(match, i, grp)

    in_set = grp >= 0
    pre_keep = mask & in_set & (bal > avg_val)

    # Only do binary search where pre_keep is true (selectivity is low)
    ck = tl.load(custkey_ptr + offs, mask=pre_keep, other=-1)

    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], n_orders, dtype=tl.int64)
    for _ in tl.static_range(0, 32):
        do_iter = lo < hi
        mid = (lo + hi) >> 1
        mid_safe = tl.minimum(mid, n_orders - 1)
        v = tl.load(sorted_ok_ptr + mid_safe, mask=do_iter, other=0)
        cond = do_iter & (v < ck)
        lo = tl.where(cond, mid + 1, lo)
        hi = tl.where(do_iter & ~cond, mid, hi)

    idx = lo
    idx_safe = tl.minimum(idx, n_orders - 1)
    in_bounds = (idx < n_orders) & pre_keep
    found_v = tl.load(sorted_ok_ptr + idx_safe, mask=in_bounds, other=-1)
    has_order = in_bounds & (found_v == ck)
    keep = pre_keep & ~has_order

    for i in tl.static_range(0, 16):
        valid = i < n_codes
        sel = keep & (grp == i)
        s = tl.sum(tl.where(sel, bal, 0.0))
        c = tl.sum(tl.where(sel, 1, 0).to(tl.int64))
        if valid:
            tl.atomic_add(numcust_ptr + i, c)
            tl.atomic_add(totbal_ptr + i, s)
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


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q22 — country-code customer-with-no-orders aggregation.

    Description:
      cuDF: extracts cntrycode from c_phone, computes unique sorted o_custkey.
      Triton: two fused passes over the customer table. Pass 1 computes the
      avg(c_acctbal) for in-set customers with positive balance in a single
      kernel. Pass 2 fuses the in-set check, above-average filter, NOT EXISTS
      via binary search over sorted unique o_custkey, and per-cntrycode group
      reduction — avoiding all intermediate masked tensors / gathers /
      scatter_add of the eager reference.

    Params:
      cntrycodes: tuple of 2-digit country code strings.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    c_custkey = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    o_custkey_unique = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)
    sorted_ok, _ = torch.sort(o_custkey_unique)

    device = c_acctbal.device
    n_cust = c_acctbal.numel()
    n_orders = sorted_ok.numel()
    log2_n = max(1, int(np.ceil(np.log2(max(n_orders, 2)))))

    codes_list = [int(c) for c in cntrycodes]
    n_codes = len(codes_list)
    assert n_codes <= 16
    codes_padded = codes_list + [-1] * (16 - n_codes)
    codes_t = torch.tensor(codes_padded, dtype=torch.int32, device=device)

    sum_t = torch.zeros(1, dtype=torch.float64, device=device)
    cnt_t = torch.zeros(1, dtype=torch.int64, device=device)
    BS1 = 4096
    grid1 = (triton.cdiv(n_cust, BS1),)
    _K._avg_kernel[grid1](
        c_acctbal, cntrycode, codes_t, n_codes,
        sum_t, cnt_t, n_cust,
        BLOCK_SIZE=BS1, num_warps=8,
    )
    avg_t = sum_t / cnt_t.to(torch.float64)

    numcust_t = torch.zeros(16, dtype=torch.int64, device=device)
    totbal_t = torch.zeros(16, dtype=torch.float64, device=device)
    BS2 = 1024
    grid2 = (triton.cdiv(n_cust, BS2),)
    _K._outer_kernel[grid2](
        c_custkey, c_acctbal, cntrycode,
        codes_t, n_codes,
        sorted_ok, n_orders, log2_n,
        avg_t,
        numcust_t, totbal_t,
        n_cust,
        BLOCK_SIZE=BS2, num_warps=4,
    )

    codes_arr = np.array(codes_list, dtype=np.int32)
    numcust_host = numcust_t[:n_codes].cpu().numpy()
    totbal_host = totbal_t[:n_codes].cpu().numpy()

    order = np.argsort(codes_arr)
    codes_sorted = codes_arr[order]
    numcust_sorted = numcust_host[order]
    totbal_sorted = totbal_host[order]

    codes_cudf = cudf.Series(codes_sorted).astype("int32").astype("str").str.zfill(2)
    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust": cudf.Series(numcust_sorted),
        "totacctbal": cudf.Series(totbal_sorted),
    })
