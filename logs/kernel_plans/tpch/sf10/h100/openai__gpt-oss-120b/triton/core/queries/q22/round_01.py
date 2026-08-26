import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd

# ----------------------------------------------------------------------
# Triton kernel source (must be written to disk before import)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# ------------------------------------------------------------------
# Kernel 1: compute sum and count for average (balance > 0 and in set)
# ------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
    reset_to_zero=["out_sum_ptr", "out_cnt_ptr"],
)
@triton.jit
def _avg_kernel(
    bal_ptr,          # float64*
    mask_ptr,         # bool*
    out_sum_ptr,      # float64*
    out_cnt_ptr,      # int64*
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_elements

    bal = tl.load(bal_ptr + offs, mask=valid, other=0.0)
    m = tl.load(mask_ptr + offs, mask=valid, other=False)

    keep = valid & m & (bal > 0.0)

    # atomic add sum
    tl.atomic_add(out_sum_ptr, tl.where(keep, bal, 0.0))
    # atomic add count (cast to int64)
    inc = tl.where(keep, 1, 0)
    tl.atomic_add(out_cnt_ptr, tl.cast(inc, tl.int64))


# ------------------------------------------------------------------
# Kernel 2: final grouped aggregation (count & sum) for qualifying rows
# ------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
    reset_to_zero=["out_sum_ptr", "out_cnt_ptr"],
)
@triton.jit
def _agg_kernel(
    bal_ptr,          # float64*
    code_ptr,         # int32*
    inmask_ptr,       # bool*
    nomask_ptr,       # bool*
    avg_val,          # float64 (scalar)
    out_sum_ptr,      # float64*  size = 100 (max two‑digit code)
    out_cnt_ptr,      # int64*    size = 100
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_elements

    bal   = tl.load(bal_ptr   + offs, mask=valid, other=0.0)
    code  = tl.load(code_ptr  + offs, mask=valid, other=0)
    inm   = tl.load(inmask_ptr+ offs, mask=valid, other=False)
    no    = tl.load(nomask_ptr+ offs, mask=valid, other=False)

    keep = valid & inm & (bal > avg_val) & no

    # only threads where keep==True contribute
    tl.atomic_add(out_sum_ptr + code, tl.where(keep, bal, 0.0))
    inc = tl.where(keep, 1, 0)
    tl.atomic_add(out_cnt_ptr + code, tl.cast(inc, tl.int64))
'''

def _load_kernels():
    """Write the kernel source to a temporary file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q22_triton_")
    path = os.path.join(tmpdir, "_q22_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q22_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load kernels once at import time
_K = _load_kernels()

def _launch_avg(
    bal: torch.Tensor,
    in_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the average‑value kernel. Returns (sum, count)."""
    n = bal.numel()
    out_sum = torch.zeros(1, dtype=torch.float64, device=bal.device)
    out_cnt = torch.zeros(1, dtype=torch.int64, device=bal.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    _K._avg_kernel[grid](
        bal,
        in_mask,
        out_sum,
        out_cnt,
        n,
        BLOCK_SIZE=4096,
    )
    return out_sum, out_cnt


def _launch_agg(
    bal: torch.Tensor,
    code: torch.Tensor,
    in_mask: torch.Tensor,
    no_order: torch.Tensor,
    avg_val: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the final grouped aggregation kernel."""
    n = bal.numel()
    # 100 possible two‑digit codes (00‑99); we allocate that many slots.
    out_sum = torch.zeros(100, dtype=torch.float64, device=bal.device)
    out_cnt = torch.zeros(100, dtype=torch.int64,   device=bal.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    _K._agg_kernel[grid](
        bal,
        code,
        in_mask,
        no_order,
        avg_val,
        out_sum,
        out_cnt,
        n,
        BLOCK_SIZE=4096,
    )
    return out_sum, out_cnt


def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,           # int32, derived from first 2 chars of c_phone
    in_cntrycode_mask: torch.Tensor,   # bool, whether cntrycode is in the target set
    o_custkey_unique: torch.Tensor,    # int64, unique custkeys from orders
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Core compute for TPC‑H Q22.
    All heavy data‑parallel work is performed in fused Triton kernels.
    """

    # ------------------------------------------------------------------
    # Step 1: average balance for customers with positive balance & target code
    # ------------------------------------------------------------------
    avg_sum, avg_cnt = _launch_avg(c_acctbal, in_cntrycode_mask)
    # Guard against zero count (should not happen for TPC‑H)
    if avg_cnt.item() == 0:
        avg_val = 0.0
    else:
        avg_val = (avg_sum / avg_cnt.to(torch.float64)).item()

    # ------------------------------------------------------------------
    # Step 2: NOT EXISTS (orders with same custkey)
    # ------------------------------------------------------------------
    # Sort unique order keys once (GPU sort)
    sorted_okeys, _ = torch.sort(o_custkey_unique)
    # Search each customer key in the sorted list
    idx = torch.searchsorted(sorted_okeys, c_custkey)
    idx_clamped = torch.clamp(idx, max=sorted_okeys.numel() - 1)
    has_order = (idx < sorted_okeys.numel()) & (sorted_okeys[idx_clamped] == c_custkey)
    no_order = ~has_order

    # ------------------------------------------------------------------
    # Step 3: fused filter + group‑by aggregation
    # ------------------------------------------------------------------
    sum_arr, cnt_arr = _launch_agg(
        c_acctbal,
        cntrycode,
        in_cntrycode_mask,
        no_order,
        avg_val,
    )

    # Keep only codes that actually have customers (cnt > 0)
    valid_idx = torch.nonzero(cnt_arr > 0, as_tuple=False).squeeze(1)

    # The indices are the country codes (already sorted ascending)
    codes_out = valid_idx.to(torch.int32)
    numcust_out = cnt_arr[valid_idx]
    totacctbal_out = sum_arr[valid_idx]

    return codes_out, numcust_out, totacctbal_out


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
    Description: TPC‑H Q22 - Global sales opportunity query. Identifies customers in
                 target country codes with above‑average balances who have placed no orders,
                 grouped and aggregated by country code.
    Params: cntrycodes (tuple[str,...]): target 2‑digit country codes.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Derive cntrycode: first 2 chars of c_phone, convert to int (codes are numeric strings)
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    # Build in‑set mask on GPU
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

    # Format cntrycode back to 2‑char zero‑padded string
    codes_cudf = cudf.Series(codes_t).astype("int32").astype("str").str.zfill(2)

    return cudf.DataFrame({
        "cntrycode": codes_cudf,
        "numcust":   cudf.Series(numcust_t),
        "totacctbal": cudf.Series(totacctbal_t),
    })
