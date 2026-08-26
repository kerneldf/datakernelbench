import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd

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
    reset_to_zero=["totals_ptr", "present_ptr"],
)
@triton.jit
def _q15_kernel(
    l_suppkey_ptr, l_price_ptr, l_disc_ptr, l_shipdate_ptr,
    s_keys_sorted_ptr, date_lo, date_hi, n_elements, n_sup,
    totals_ptr, present_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    # Parallel workload: process BLOCK_SIZE elements per CTAs
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Load bounds
    mask = offs < n_elements
    date = tl.load(l_shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (date >= date_lo) & (date < date_hi)
    local_suppkey = tl.load(l_suppkey_ptr + offs, mask=keep, other=0)
    price = tl.load(l_price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(l_disc_ptr + offs, mask=keep, other=0.0)

    # Compute revenue per row
    revenue = price * (1.0 - disc)

    # Binary search in sorted supplier keys (registers block)
    lo = 0
    hi = n_sup
    found = tl.where(keep, True, False)
    pos = 0
    for _ in range(16):  # binary search unroll
        if hi - lo == 0:
            found &= False
            break
        mid = (lo + hi) // 2
        mid_key = tl.load(s_keys_sorted_ptr + mid)
        cmp = tl.where(local_suppkey > mid_key, 1, tl.where(local_suppkey < mid_key, -1, 0))
        lo = tl.where(cmp > 0, mid + 1, lo)
        hi = tl.where(cmp < 0, mid, hi)
        pos = tl.where(keep, tl.where(cmp == 0, mid, pos), 0)
        found &= (keep & (cmp == 0))

    # Atomic reduce into totals array
    tl.atomic_add(totals_ptr + pos, tl.where(found, revenue, 0.0))
    # Atomic set presence flag
    tl.atomic_max(present_ptr + pos, tl.where(found, 1, 0))

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [256, 512, 1024]
        for w in [4]
        for s in [1]
    ],
    key=["n_elements"],
)
@triton.jit
def _q15_final_kernel(
    s_keys_ptr, totals_ptr, present_ptr, n_sup,
    max_ptr, sel_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_sup
    p = tl.load(present_ptr + offs, mask=mask, other=0)
    t = tl.load(totals_ptr + offs, mask=mask, other=0.0)
    k = tl.load(s_keys_ptr + offs, mask=mask, other=0)
    # Find max revenue among present suppliers
    max_rev = tl.load(max_ptr)
    is_selected = (p > 0) & (t == max_rev)
    tl.atomic_cas(sel_ptr, False, True)
    # Compact selection by writing indices
    if tl.any(is_selected):
        idx_ptr = tl.full((BLOCK_SIZE,), -1, dtype=tl.int64)
        idx_ptr = tl.where(is_selected, offs, idx_ptr)
        max_idx = tl.where(is_selected, idx_ptr, -1)
        leader = tl.argmax(max_idx >= 0, dim=0)
        sel_idx = tl.load(sel_ptr).to(tl.int64)
        tl.atomic_add(sel_ptr, tl.where(leader < BLOCK_SIZE, 1, 0))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path = os.path.join(tmpdir, "_q15_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q15_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _launch_q15(
    l_suppkey_t: torch.Tensor,
    l_price_t: torch.Tensor,
    l_disc_t: torch.Tensor,
    l_shipdate_t: torch.Tensor,
    s_keys_sorted_t: torch.Tensor,
    n_sup: int,
    date_lo: int,
    date_hi: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_elements = l_suppkey_t.numel()
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=l_suppkey_t.device)
    present_sorted = torch.zeros(n_sup, dtype=torch.int8, device=l_suppkey_t.device)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q15_kernel[grid](
        l_suppkey_t, l_price_t, l_disc_t, l_shipdate_t,
        s_keys_sorted_t,
        date_lo, date_hi, n_elements, n_sup,
        totals_sorted, present_sorted,
    )

    # Finalize: select present suppliers with max revenue
    max_revenue, _ = totals_sorted[present_sorted > 0].max(dim=0)
    selected_mask = present_sorted & (totals_sorted == max_revenue)
    selected_idx = torch.nonzero(selected_mask, as_tuple=False).squeeze(1)
    sel_revenues = totals_sorted[selected_idx]
    sel_keys = s_keys_sorted_t[sel_keys_sorted_t.sort().indices][selected_idx]
    return selected_idx, sel_keys, sel_revenues

def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s_sorted, _ = torch.sort(s_suppkey)
    return _launch_q15(
        l_suppkey, l_extendedprice, l_discount, l_shipdate_days,
        s_sorted,
        s_suppkey.numel(),
        shipdate_lo_days, shipdate_hi_days,
    )

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1996-01-01",
    shipdate_hi: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
      WITH revenue AS (
        SELECT l_suppkey AS supplier_no,
               SUM(l_extendedprice * (1 - l_discount)) AS total_revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '1996-01-01' AND l_shipdate < DATE '1996-04-01'
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;
    Description: TPC-H Q15 — find supplier(s) with the top revenue in a given quarter.
    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    sel_idx_t, sel_keys_t, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # Use indices to gather string/phone columns from cuDF supplier table
    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
