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

# Kernel 1: compute sum and count of c_acctbal where in_set & acctbal > 0
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["sum_ptr", "cnt_ptr"],
)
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
    # in_set check via unrolled loop over codes (n_codes is small, e.g., 7)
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


# Kernel 2: fused outer pass — for each customer:
#   in_set & (acctbal > avg) & NOT EXISTS (orders) → group by cntrycode
# Uses binary search over sorted unique o_custkey
# Aggregates into per-group accumulators (n_codes groups)
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["numcust_ptr", "totbal_ptr"],
)
@triton.jit
def _outer_kernel(
    custkey_ptr, acctbal_ptr, cntrycode_ptr,
    codes_ptr, n_codes,
    sorted_ok_ptr, n_orders,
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
    ck = tl.load(custkey_ptr + offs, mask=mask, other=0)

    # Determine group index: which code in codes[] does cc match? (-1 if none)
    grp = tl.full([BLOCK_SIZE], -1, dtype=tl.int32)
    for i in tl.static_range(0, 16):
        valid = i < n_codes
        code_i = tl.load(codes_ptr + i, mask=valid, other=-1)
        match = valid & (cc == code_i)
        grp = tl.where(match, i, grp)

    in_set = grp >= 0
    pre_keep = mask & in_set & (bal > avg_val)

    # Binary search: find lower_bound of ck in sorted_ok
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], n_orders, dtype=tl.int64)
    # log2(n_orders) iterations; n_orders up to ~15M → 24 iters is plenty
    for _ in tl.static_range(0, 25):
        mid = (lo + hi) // 2
        mid_safe = tl.minimum(mid, n_orders - 1)
        in_range = mid < n_orders
        v = tl.load(sorted_ok_ptr + mid_safe, mask=in_range, other=0)
        # if v < ck: lo = mid+1 else hi = mid
        cond = in_range & (v < ck)
        lo = tl.where(cond, mid + 1, lo)
        hi = tl.where(cond, hi, mid)

    idx = lo
    idx_safe = tl.minimum(idx, n_orders - 1)
    in_bounds = idx < n_orders
    found_v = tl.load(sorted_ok_ptr + idx_safe, mask=in_bounds, other=0)
    has_order = in_bounds & (found_v == ck)
    no_order = ~has_order

    keep = pre_keep & no_order

    # Per-group reduction: for each of up to 16 groups, sum bal & count
    for i in tl.static_range(0, 16):
        valid = i < n_codes
        sel = keep & (grp == i)
        s = tl.sum(tl.where(sel, bal, 0.0))
        c = tl.sum(tl.where(sel, 1, 0).to(tl.int64))
        # only emit if valid group
        # use atomic with mask via conditional: do unconditionally but s/c are 0 if invalid
        # But we still need to avoid out-of-bounds atomic on invalid i. Guard with valid.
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
      cuDF: extracts cntrycode from c_phone (string slice → int32), gets unique
            o_custkey from orders, sorts them on the GPU.
      Triton (fused GPU path):
        1. Pass 1 (`_avg_kernel`): single fused scan of customers computing
           sum and count for `c_acctbal > 0 AND cntrycode IN (...)` → average.
        2. Pass 2 (`_outer_kernel`): single fused scan of customers performing
           in-set check, average filter, NOT EXISTS via binary search over
           sorted unique o_custkey, AND per-group (cntrycode) atomic
           reduction — all in one kernel launch.
        Final tiny ordering step on host/cuDF.
      Wins vs the eager Torch reference: avoids materializing intermediate
      boolean masks and gathered tensors (`avg_mask`, `outer_mask`, gathered
      `f_cntry`/`f_bal`), avoids `torch.unique`/`scatter_add` over the full
      filtered set, and fuses the binary-search NOT EXISTS with the group-by
      reduction in registers.

    Params:
      cntrycodes: tuple of 2-digit country code strings to include.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # cuDF prep
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    # Tensors
    c_custkey = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode = torch.as_tensor(cntry_series.to_cupy(), dtype=torch.int32)
    o_custkey_unique = torch.as_tensor(o_custkey_unique_series.to_cupy(), dtype=torch.int64)
    sorted_ok, _ = torch.sort(o_custkey_unique)

    device = c_acctbal.device
    n_cust = c_acctbal.numel()
    n_orders = sorted_ok.numel()

    # Codes tensor (int32), pad-aware via n_codes parameter
    codes_list = [int(c) for c in cntrycodes]
    n_codes = len(codes_list)
    assert n_codes <= 16, "kernel supports up to 16 codes"
    # pad to 16 with sentinel -1 so OOB loads don't matter (we mask by valid)
    codes_padded = codes_list + [-1] * (16 - n_codes)
    codes_t = torch.tensor(codes_padded, dtype=torch.int32, device=device)

    # Pass 1: average
    sum_t = torch.zeros(1, dtype=torch.float64, device=device)
    cnt_t = torch.zeros(1, dtype=torch.int64, device=device)
    grid1 = lambda meta: (triton.cdiv(n_cust, meta["BLOCK_SIZE"]),)
    _K._avg_kernel[grid1](
        c_acctbal, cntrycode, codes_t, n_codes,
        sum_t, cnt_t, n_cust,
    )
    # avg as 1-elem fp64 tensor for kernel 2
    avg_t = (sum_t / cnt_t.to(torch.float64))

    # Pass 2: outer + group-by
    numcust_t = torch.zeros(16, dtype=torch.int64, device=device)
    totbal_t = torch.zeros(16, dtype=torch.float64, device=device)
    grid2 = lambda meta: (triton.cdiv(n_cust, meta["BLOCK_SIZE"]),)
    _K._outer_kernel[grid2](
        c_custkey, c_acctbal, cntrycode,
        codes_t, n_codes,
        sorted_ok, n_orders,
        avg_t,
        numcust_t, totbal_t,
        n_cust,
    )

    # Slice valid groups and order by cntrycode (small, do on host/cuDF)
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
