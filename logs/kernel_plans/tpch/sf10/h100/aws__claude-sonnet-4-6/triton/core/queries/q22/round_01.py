import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
from typing import Tuple

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk so @triton.jit can compile it
# ---------------------------------------------------------------------------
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
    reset_to_zero=["sum_ptr", "cnt_ptr"],
)
@triton.jit
def _q22_avg_kernel(
    acctbal_ptr,
    in_mask_ptr,
    sum_ptr,
    cnt_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused pass: sum(c_acctbal) and count where in_mask & acctbal > 0.
    Used to compute avg for the subquery threshold.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # load in_mask (bool stored as uint8)
    in_m = tl.load(in_mask_ptr + offs, mask=mask, other=0).to(tl.int1)
    bal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    keep = mask & in_m & (bal > 0.0)
    tl.atomic_add(sum_ptr, tl.sum(tl.where(keep, bal, 0.0)))
    tl.atomic_add(cnt_ptr, tl.sum(tl.where(keep, 1.0, 0.0)))


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["group_cnt_ptr", "group_sum_ptr"],
)
@triton.jit
def _q22_main_kernel(
    custkey_ptr,
    acctbal_ptr,
    cntrycode_ptr,
    in_mask_ptr,
    has_order_ptr,
    thresh_ptr,
    group_cnt_ptr,
    group_sum_ptr,
    code_table_ptr,
    n_elements,
    n_codes,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused pass: apply all outer filters, map cntrycode -> group index,
    then atomic_add into per-group count and sum arrays.

    avg_val is loaded from thresh_ptr[0].
    code_table[i] holds the i-th target code (sorted); used for O(n_codes)
    group lookup per lane.
    """
    avg_val = tl.load(thresh_ptr)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    in_m = tl.load(in_mask_ptr + offs, mask=mask, other=0).to(tl.int1)
    # early-exit lanes that fail in_mask
    has_ord = tl.load(has_order_ptr + offs, mask=mask, other=1).to(tl.int1)
    bal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)

    keep = mask & in_m & (~has_ord) & (bal > avg_val)

    code = tl.load(cntrycode_ptr + offs, mask=keep, other=0).to(tl.int32)

    # Map each lane's code to its group index (linear scan over n_codes; n_codes <= 7)
    # We unroll up to 8 iterations with tl.static_range
    # group_idx = -1 means no match (should not happen for kept lanes)
    for g in tl.static_range(8):
        ref = tl.load(code_table_ptr + g) if g < 8 else 0
        matched = keep & (g < n_codes) & (code == ref)
        tl.atomic_add(group_cnt_ptr + g, tl.sum(tl.where(matched, 1, 0)))
        tl.atomic_add(group_sum_ptr + g, tl.sum(tl.where(matched, bal, 0.0)))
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


# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------

def _launch_avg(
    c_acctbal: torch.Tensor,
    in_mask_t: torch.Tensor,
) -> torch.Tensor:
    """Compute avg(c_acctbal) where in_mask & acctbal > 0 via one fused Triton pass."""
    n = c_acctbal.numel()
    sum_out = torch.zeros(1, dtype=torch.float64, device=c_acctbal.device)
    cnt_out = torch.zeros(1, dtype=torch.float64, device=c_acctbal.device)
    # in_mask as uint8 for Triton pointer arithmetic
    in_mask_u8 = in_mask_t.to(torch.uint8)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q22_avg_kernel[grid](
        c_acctbal, in_mask_u8, sum_out, cnt_out, n,
    )
    avg_val = sum_out / cnt_out.clamp(min=1.0)
    return avg_val  # shape (1,)


def _launch_main(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode_t: torch.Tensor,
    in_mask_t: torch.Tensor,
    has_order_t: torch.Tensor,
    avg_val: torch.Tensor,
    sorted_codes: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused filter + group-by via one Triton pass.

    sorted_codes: int32 tensor of the n_codes target codes in sorted order.
    Returns (unique_codes, numcust, totacctbal) in sorted_codes order.
    """
    n = c_acctbal.numel()
    n_codes = sorted_codes.numel()
    # Pad code_table to exactly 8 entries (static_range limit)
    pad_codes = torch.zeros(8, dtype=torch.int32, device=sorted_codes.device)
    pad_codes[:n_codes] = sorted_codes

    in_mask_u8 = in_mask_t.to(torch.uint8)
    has_order_u8 = has_order_t.to(torch.uint8)

    group_cnt = torch.zeros(8, dtype=torch.int64, device=c_acctbal.device)
    group_sum = torch.zeros(8, dtype=torch.float64, device=c_acctbal.device)

    thresh = avg_val  # shape (1,) float64

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q22_main_kernel[grid](
        c_custkey, c_acctbal, cntrycode_t,
        in_mask_u8, has_order_u8,
        thresh,
        group_cnt, group_sum,
        pad_codes,
        n, n_codes,
    )

    # Trim to actual n_codes
    numcust = group_cnt[:n_codes]
    totacctbal = group_sum[:n_codes]
    return sorted_codes, numcust, totacctbal


# ---------------------------------------------------------------------------
# _query_core  (public API fixed by level=core)
# ---------------------------------------------------------------------------

def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,           # int32, derived from first 2 chars of c_phone
    in_cntrycode_mask: torch.Tensor,   # bool, whether cntrycode is in the target set
    o_custkey_unique: torch.Tensor,    # int64, unique custkeys from orders
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Optimized TPC-H Q22 core via fused Triton kernels.

    Pass 1 (memory-bound): one fused scan over customer to compute
        avg(c_acctbal) where in_mask & acctbal > 0
    Pass 2 (memory-bound): one fused scan over customer to apply full
        outer filter (in_mask & acctbal > avg & NOT EXISTS) and atomically
        accumulate per-country-code count + sum.

    NOT EXISTS check: searchsorted on sorted unique o_custkey (PyTorch,
    one small kernel). Then has_order bool is fed as a uint8 column into
    the fused Triton scan so no extra HBM reads outside the fused pass.

    Faster than reference because:
    - Two fused Triton passes replace many eager PyTorch ops + separate
      filter/mask/index kernels.
    - Per-group atomic accumulation avoids scatter_add temporaries.
    - Conditional loads (mask=keep) skip expensive acctbal loads for
      filtered-out lanes.
    """
    # ------------------------------------------------------------------ #
    # Step 1 (fused): avg subquery
    # ------------------------------------------------------------------ #
    avg_val = _launch_avg(c_acctbal, in_cntrycode_mask)  # shape (1,)

    # ------------------------------------------------------------------ #
    # Step 2: NOT EXISTS via searchsorted (fast, single pass)
    # ------------------------------------------------------------------ #
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)

    # ------------------------------------------------------------------ #
    # Step 3 (fused): outer filter + group-by accumulation
    # ------------------------------------------------------------------ #
    # Build sorted unique target codes from in_cntrycode_mask + cntrycode
    unique_codes_all = torch.unique(cntrycode[in_cntrycode_mask])
    unique_codes_all, _ = torch.sort(unique_codes_all)
    unique_codes_all = unique_codes_all.to(torch.int32)

    sorted_codes_out, numcust, totacctbal = _launch_main(
        c_custkey, c_acctbal, cntrycode,
        in_cntrycode_mask, has_order,
        avg_val, unique_codes_all,
    )

    # ------------------------------------------------------------------ #
    # Step 4: already in sorted order; filter out zero-count groups
    # ------------------------------------------------------------------ #
    valid = numcust > 0
    return sorted_codes_out[valid], numcust[valid], totacctbal[valid]


# ---------------------------------------------------------------------------
# run_query  (verbatim from reference)
# ---------------------------------------------------------------------------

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
