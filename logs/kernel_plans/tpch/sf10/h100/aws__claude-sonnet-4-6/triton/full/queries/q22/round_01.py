import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import cupy as cp
import numpy as np
from typing import Tuple

# ---------------------------------------------------------------------------
# Triton kernel source – all @triton.jit definitions live here
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Kernel 1: fused scan to compute avg_acctbal
#   - loads cntrycode, acctbal
#   - filters: in_set & acctbal > 0
#   - accumulates sum and count via atomic_add
# ---------------------------------------------------------------------------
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
def _avg_scan_kernel(
    cntrycode_ptr,   # int32
    acctbal_ptr,     # float64
    codes_ptr,       # int32[n_codes]: the valid country code values
    n_codes,         # int32 scalar
    sum_ptr,         # float64[1]: accumulator
    cnt_ptr,         # int64[1]: count
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # load cntrycode and acctbal
    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)
    bal   = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)

    # check membership in set: iterate over small set
    in_set = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for i in tl.static_range(0, 16):
        code_val = tl.load(codes_ptr + i, mask=(i < n_codes), other=-9999)
        in_set = in_set | (cntry == code_val)

    keep = mask & in_set & (bal > 0.0)

    # accumulate
    local_sum = tl.sum(tl.where(keep, bal, 0.0))
    local_cnt = tl.sum(tl.where(keep, 1, 0).to(tl.int64))
    tl.atomic_add(sum_ptr, local_sum)
    tl.atomic_add(cnt_ptr, local_cnt)


# ---------------------------------------------------------------------------
# Kernel 2: fused outer scan
#   - filters: in_set & acctbal > avg_val & no_order (via hash-set probe)
#   - for each passing row, atomic increments per-cntrycode numcust and totacctbal
# We use a small hash table for o_custkey lookup.
# Group outputs: up to MAX_GROUPS groups, indexed by cntrycode (stored in slots)
# ---------------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["numcust_ptr", "totacctbal_ptr"],
)
@triton.jit
def _outer_scan_kernel(
    custkey_ptr,      # int64[n]
    cntrycode_ptr,    # int32[n]
    acctbal_ptr,      # float64[n]
    codes_ptr,        # int32[n_codes]: valid country codes (sorted)
    n_codes,          # scalar int32
    avg_ptr,          # float64[1]: threshold
    ht_keys_ptr,      # int64[ht_size]: hash table keys for o_custkey
    ht_size,          # int32 scalar (power of 2)
    numcust_ptr,      # int64[n_codes]: per-code count  (reset_to_zero)
    totacctbal_ptr,   # float64[n_codes]: per-code sum  (reset_to_zero)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    avg_val = tl.load(avg_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntry   = tl.load(cntrycode_ptr + offs, mask=mask, other=-1)
    bal     = tl.load(acctbal_ptr   + offs, mask=mask, other=0.0)

    # membership in set
    in_set = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    code_idx = tl.zeros([BLOCK_SIZE], dtype=tl.int32)  # which slot in codes_ptr
    for i in tl.static_range(0, 16):
        code_val = tl.load(codes_ptr + i, mask=(i < n_codes), other=-9999)
        match = (cntry == code_val)
        in_set = in_set | match
        code_idx = tl.where(match, i, code_idx)

    # above-average filter
    above_avg = bal > avg_val

    # early exit lane: in_set & above_avg
    candidate = mask & in_set & above_avg

    # NOT EXISTS check via open-addressing hash table probe
    ckey = tl.load(custkey_ptr + offs, mask=candidate, other=0)

    # FNV-1a-inspired hash: mix ckey
    ht_mask = ht_size - 1  # ht_size is power of 2
    h = (ckey * 2654435761) & ht_mask
    # probe up to 8 steps
    has_order = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for step in tl.static_range(0, 8):
        slot = (h + step) & ht_mask
        stored = tl.load(ht_keys_ptr + slot, mask=candidate, other=-1)
        found = (stored == ckey) & candidate
        has_order = has_order | found

    keep = candidate & (~has_order)

    # scatter into per-code accumulators (n_codes <= 16, use static_range)
    for i in tl.static_range(0, 16):
        lane_matches = keep & (code_idx == i) & (i < n_codes)
        cnt_contrib = tl.sum(tl.where(lane_matches, 1, 0).to(tl.int64))
        bal_contrib = tl.sum(tl.where(lane_matches, bal, 0.0))
        tl.atomic_add(numcust_ptr   + i, cnt_contrib, mask=(i < n_codes))
        tl.atomic_add(totacctbal_ptr + i, bal_contrib, mask=(i < n_codes))
'''


# ---------------------------------------------------------------------------
# Load kernels from disk
# ---------------------------------------------------------------------------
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
# Helper: build open-addressing hash table for o_custkey (NOT EXISTS check)
# ---------------------------------------------------------------------------
def _build_ht(o_custkey: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """
    Build a simple open-addressing hash table on GPU.
    Returns (ht_keys, ht_size) where ht_keys is a int64 tensor of size ht_size.
    Empty slots are marked with -1.
    Uses torch scatter for GPU-friendly construction.
    """
    n = o_custkey.numel()
    # size = next power of 2 >= 2*n for ~50% load factor
    ht_size = 1
    while ht_size < 2 * n:
        ht_size <<= 1

    ht_keys = torch.full((ht_size,), -1, dtype=torch.int64, device=o_custkey.device)

    # Insert using linear probing on GPU via scatter_
    # We use a Python loop over probe steps (max 8); this is a one-time build
    ht_mask_val = ht_size - 1
    h = (o_custkey * 2654435761) & ht_mask_val

    # Insert all keys; use atomic CAS simulation via scatter
    # Strategy: scatter into initial slots, then resolve collisions with cupy
    # Use cupy for the HT build (one-time cost, ~15M rows)
    ht_np = cp.full(ht_size, -1, dtype=cp.int64)
    keys_cp = cp.asarray(o_custkey)
    h_cp = (keys_cp * cp.int64(2654435761)) & cp.int64(ht_mask_val)

    # Linear probe insertion on CPU-side logic with cupy vectorization:
    # We do up to 8 probe steps; for each step, find empty slots among remaining keys
    inserted = cp.zeros(n, dtype=cp.bool_)
    for step in range(64):
        if int(cp.sum(~inserted)) == 0:
            break
        slot = (h_cp + step) & cp.int64(ht_mask_val)
        # Among not-yet-inserted keys, try to insert at slot
        active = ~inserted
        active_slots = slot[active]
        active_keys = keys_cp[active]
        # Check which slots are empty
        occupied = ht_np[active_slots]
        can_insert = (occupied == -1) | (occupied == active_keys)
        # Insert where possible (first-write-wins — race-free since we use indices)
        # Use scatter: only first key per slot wins
        insert_slots = active_slots[can_insert]
        insert_keys  = active_keys[can_insert]
        # Scatter (may have duplicates, last wins but all same-key so ok)
        ht_np[insert_slots] = insert_keys
        # Mark as inserted those we just placed
        active_indices = cp.where(active)[0]
        inserted[active_indices[can_insert]] = True

    ht_keys = torch.as_tensor(ht_np, device=o_custkey.device)
    return ht_keys, ht_size


# ---------------------------------------------------------------------------
# Core query logic
# ---------------------------------------------------------------------------
def _query_core(
    c_custkey:      torch.Tensor,   # int64[N]
    c_acctbal:      torch.Tensor,   # float64[N]
    cntrycode:      torch.Tensor,   # int32[N]
    codes_tensor:   torch.Tensor,   # int32[n_codes] padded to 16
    n_codes:        int,
    o_custkey_unique: torch.Tensor, # int64[M]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs two fused Triton scans over the customer table:
      1. avg_scan: compute avg(c_acctbal) where in_set & acctbal > 0
      2. outer_scan: filter in_set & acctbal > avg & no_order, group-agg by cntrycode
    Hash table built on GPU for NOT EXISTS probe.
    """
    device = c_custkey.device
    N = c_custkey.numel()

    # --- Pass 1: compute average ---
    sum_acc = torch.zeros(1, dtype=torch.float64, device=device)
    cnt_acc = torch.zeros(1, dtype=torch.int64,   device=device)

    grid1 = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    _K._avg_scan_kernel[grid1](
        cntrycode, c_acctbal, codes_tensor, n_codes,
        sum_acc, cnt_acc, N,
    )

    avg_val = sum_acc / cnt_acc.to(torch.float64)
    avg_ptr = avg_val  # shape [1], float64

    # --- Build hash table for NOT EXISTS ---
    ht_keys, ht_size = _build_ht(o_custkey_unique)

    # --- Pass 2: outer scan with group aggregation ---
    numcust_out   = torch.zeros(n_codes, dtype=torch.int64,   device=device)
    totacctbal_out = torch.zeros(n_codes, dtype=torch.float64, device=device)

    grid2 = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    _K._outer_scan_kernel[grid2](
        c_custkey, cntrycode, c_acctbal,
        codes_tensor, n_codes,
        avg_ptr,
        ht_keys, ht_size,
        numcust_out, totacctbal_out,
        N,
    )

    return numcust_out, totacctbal_out


def run_query(
    tables: dict[str, cudf.DataFrame],
    cntrycodes: tuple[str, ...] = ('13', '31', '23', '29', '30', '18', '17'),
) -> cudf.DataFrame:
    """
    SQL:
        SELECT cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
        FROM (
            SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
            FROM customer
            WHERE substring(c_phone FROM 1 FOR 2) IN ('13','31','23','29','30','18','17')
              AND c_acctbal > (
                    SELECT avg(c_acctbal) FROM customer
                    WHERE c_acctbal > 0.00
                      AND substring(c_phone FROM 1 FOR 2) IN ('13','31','23','29','30','18','17'))
              AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)
        ) AS custsale
        GROUP BY cntrycode ORDER BY cntrycode;

    Description:
        TPC-H Q22 – Global sales opportunity query.
        Identifies customers in target country codes with above-average account balances
        who have placed no orders, grouped and aggregated by country code.

        Hot path (memory-bound scan, ~1.5M customer rows):
          - cuDF: string slice + isin for cntrycode; unique o_custkey from orders.
          - Triton Pass 1: fused scan to compute avg(acctbal | in_set & acctbal>0) —
            one HBM pass, two atomic_adds.
          - GPU HT build: open-addressing hash table for 15M unique custkeys (NOT EXISTS).
          - Triton Pass 2: fused scan — in_set & above_avg & not_in_HT filter,
            per-cntrycode scatter_add via static_range over ≤16 groups — one HBM pass.
        Result assembled from small (≤7) output tensors, formatted in cuDF.

    Params:
        tables: dict mapping table names to cudf.DataFrame.
        cntrycodes: tuple of 2-digit country code strings to include.
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]

    # --- cuDF: derive cntrycode (int32), isin mask ---
    cntry_series = df_customer["c_phone"].str.slice(0, 2).astype("int32")

    codes_int_sorted = sorted(int(c) for c in cntrycodes)
    n_codes = len(codes_int_sorted)

    # pad codes to 16 for static_range in kernel
    codes_padded = codes_int_sorted + [-9999] * (16 - n_codes)
    codes_tensor = torch.tensor(codes_padded, dtype=torch.int32,
                                device="cuda")

    # Filter customer table to in-set rows only (reduces transfer size for HT probe)
    # Actually we pass all rows to Triton; Triton handles the filter.

    # --- Unique o_custkey ---
    o_custkey_unique_series = df_orders["o_custkey"].unique()

    # --- Tensors ---
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_acctbal_t = torch.as_tensor(df_customer["c_acctbal"].to_cupy(), dtype=torch.float64)
    cntrycode_t = torch.as_tensor(cntry_series.to_cupy(),             dtype=torch.int32)
    o_custkey_t = torch.as_tensor(o_custkey_unique_series.to_cupy(),  dtype=torch.int64)

    # --- Run fused Triton passes ---
    numcust_t, totacctbal_t = _query_core(
        c_custkey_t, c_acctbal_t, cntrycode_t,
        codes_tensor, n_codes,
        o_custkey_t,
    )

    # --- Assemble result ---
    # codes_int_sorted is already sorted ascending → ORDER BY cntrycode satisfied
    codes_np = np.array(codes_int_sorted, dtype=np.int32)

    # Filter out groups with zero customers
    numcust_np   = numcust_t.cpu().numpy()
    totacctbal_np = totacctbal_t.cpu().numpy()

    nonempty = numcust_np > 0
    codes_out    = codes_np[nonempty]
    numcust_out  = numcust_np[nonempty]
    totbal_out   = totacctbal_np[nonempty]

    # Format cntrycode as zero-padded 2-char string
    codes_str = [str(c).zfill(2) for c in codes_out.tolist()]

    return cudf.DataFrame({
        "cntrycode":  cudf.Series(codes_str,   dtype="object"),
        "numcust":    cudf.Series(numcust_out,  dtype="int64"),
        "totacctbal": cudf.Series(totbal_out,   dtype="float64"),
    })
