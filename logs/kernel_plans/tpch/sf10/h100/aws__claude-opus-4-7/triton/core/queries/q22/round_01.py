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

# Kernel 1: Fused average computation.
# Computes sum(c_acctbal) and count where (cntrycode in set) AND (c_acctbal > 0).
# One pass: filter+reduce, atomic add to global accumulators.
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
    acctbal_ptr, in_mask_ptr,
    sum_ptr, cnt_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    in_set = tl.load(in_mask_ptr + offs, mask=mask, other=0).to(tl.int1)
    keep = mask & in_set & (acctbal > 0.0)
    bal_kept = tl.where(keep, acctbal, 0.0)
    cnt_kept = tl.where(keep, 1, 0).to(tl.int64)
    tl.atomic_add(sum_ptr, tl.sum(bal_kept))
    tl.atomic_add(cnt_ptr, tl.sum(cnt_kept))


# Kernel 2: NOT EXISTS marker via binary search over sorted unique o_custkey.
# For each customer custkey, set has_order[i] = 1 if found, else 0.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [256, 512, 1024]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_cust", "n_orders"],
)
@triton.jit
def _has_order_kernel(
    custkey_ptr, sorted_okeys_ptr, has_order_ptr,
    n_cust, n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cust
    key = tl.load(custkey_ptr + offs, mask=mask, other=0)
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], n_orders, dtype=tl.int64)
    # Binary search: find lower_bound
    # n_orders up to ~1.5M; log2 ~ 21 iterations
    for _ in tl.static_range(0, 32):
        cont = lo < hi
        mid = (lo + hi) >> 1
        mid_clamped = tl.where(cont, mid, 0)
        val = tl.load(sorted_okeys_ptr + mid_clamped, mask=mask & cont, other=0)
        go_right = cont & (val < key)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(cont & ~go_right, mid, hi)
    # lo is lower_bound; check equality
    idx = tl.where(lo < n_orders, lo, 0)
    found_val = tl.load(sorted_okeys_ptr + idx, mask=mask & (lo < n_orders), other=-1)
    has = mask & (lo < n_orders) & (found_val == key)
    tl.store(has_order_ptr + offs, has.to(tl.int8), mask=mask)


# Kernel 3: Fused outer-filter + group-by aggregation over fixed small group set.
# Country codes are mapped via a small lookup table (max code 99). For each row:
#   if in_set AND acctbal > avg AND NOT has_order: bump count[code], add bal to sum[code].
# We use atomic_add on per-group accumulators of size N_GROUPS (= number of target codes).
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["count_ptr", "sum_ptr"],
)
@triton.jit
def _groupby_kernel(
    cntrycode_ptr, acctbal_ptr, in_mask_ptr, has_order_ptr,
    code_to_grp_ptr,         # int32[100], -1 if not in set, else group index
    avg_ptr,                 # float64 scalar
    count_ptr, sum_ptr,      # int64[N_GROUPS], float64[N_GROUPS]
    n_elements,
    N_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    avg_val = tl.load(avg_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)
    bal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    in_set = tl.load(in_mask_ptr + offs, mask=mask, other=0).to(tl.int1)
    has_o = tl.load(has_order_ptr + offs, mask=mask, other=1).to(tl.int1)
    keep = mask & in_set & (bal > avg_val) & (~has_o)
    # Lookup group index (0..N_GROUPS-1); cntry guaranteed 0..99 for in_set rows
    cntry_safe = tl.where((cntry >= 0) & (cntry < 100), cntry, 0)
    grp = tl.load(code_to_grp_ptr + cntry_safe, mask=keep, other=-1)
    # For each group, accumulate via masked atomic
    for g in tl.static_range(0, N_GROUPS):
        sel = keep & (grp == g)
        bal_sel = tl.where(sel, bal, 0.0)
        cnt_sel = tl.where(sel, 1, 0).to(tl.int64)
        s = tl.sum(bal_sel)
        c = tl.sum(cnt_sel)
        tl.atomic_add(sum_ptr + g, s)
        tl.atomic_add(count_ptr + g, c)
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
    cntrycode: torch.Tensor,           # int32
    in_cntrycode_mask: torch.Tensor,   # bool
    o_custkey_unique: torch.Tensor,    # int64
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused Triton hot path for TPC-H Q22.

    Pipeline:
      1) `_avg_kernel`: single fused pass over (c_acctbal, in_mask) computing
         sum and count for the avg subquery (memory-bound scan).
      2) Sort `o_custkey_unique` once on GPU (torch.sort).
      3) `_has_order_kernel`: for each c_custkey, binary-search sorted unique
         o_custkey -> int8 has_order flag (fully fused per row, register-only state).
      4) `_groupby_kernel`: single fused pass over (cntrycode, acctbal, in_mask,
         has_order) doing the outer filter (in_set AND acctbal>avg AND NOT EXISTS)
         and a small fixed-size group-by (one accumulator slot per target code)
         via atomic_add. Group set is encoded as a 100-entry lookup table.
      5) Return per-group (codes, count, sum) sorted by code (sorted by construction).

    Why faster: fewer cuDF/Torch round-trips, fewer HBM passes (each column read
    at most twice), no boolean-indexed materializations, no torch.unique pass.
    """
    device = c_acctbal.device
    n = c_acctbal.numel()

    # ---- Step 1: avg via fused kernel ----
    in_mask_u8 = in_cntrycode_mask.to(torch.int8)
    sum_t = torch.zeros(1, dtype=torch.float64, device=device)
    cnt_t = torch.zeros(1, dtype=torch.int64, device=device)
    grid_n = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._avg_kernel[grid_n](c_acctbal, in_mask_u8, sum_t, cnt_t, n)
    avg_t = (sum_t / cnt_t.to(torch.float64))  # shape [1]

    # ---- Step 2: sort unique o_custkey ----
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    n_orders = sorted_okeys.numel()

    # ---- Step 3: has_order via binary search kernel ----
    has_order = torch.empty(n, dtype=torch.int8, device=device)
    grid_cust = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._has_order_kernel[grid_cust](
        c_custkey, sorted_okeys, has_order, n, n_orders,
    )

    # ---- Step 4: build group lookup table ----
    # Determine the unique target codes from in_cntrycode_mask via cntrycode values.
    # Easier: derive from the cntrycode values where in_mask is true; but to keep
    # _query_core dependency-free, we compute distinct codes present in masked rows.
    masked_codes = cntrycode[in_cntrycode_mask]
    unique_codes = torch.unique(masked_codes)  # sorted ascending by torch.unique
    n_groups = int(unique_codes.numel())

    code_to_grp = torch.full((100,), -1, dtype=torch.int32, device=device)
    code_to_grp[unique_codes.to(torch.int64)] = torch.arange(
        n_groups, dtype=torch.int32, device=device
    )

    count_t = torch.zeros(n_groups, dtype=torch.int64, device=device)
    grp_sum_t = torch.zeros(n_groups, dtype=torch.float64, device=device)

    # N_GROUPS must be a constexpr; pass via meta closure.
    grid_g = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._groupby_kernel[grid_g](
        cntrycode, c_acctbal, in_mask_u8, has_order,
        code_to_grp, avg_t,
        count_t, grp_sum_t,
        n,
        N_GROUPS=n_groups,
    )

    return unique_codes.to(torch.int32), count_t, grp_sum_t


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
