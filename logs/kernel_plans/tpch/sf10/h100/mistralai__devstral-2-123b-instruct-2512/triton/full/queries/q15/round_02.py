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
        for s in [1, 2]
    ],
    key=["n_lineitem"],
    reset_to_zero=["totals_ptr", "present_ptr"],
)
@triton.jit
def _q15_search_kernel(
    key, sorted_arr_ptr, n_sorted, BLOCK_SIZE: tl.constexpr,
):
    # Binary search implementation
    lo = 0
    hi = n_sorted
    while lo < hi:
        mid = (lo + hi) // 2
        mid_val = tl.load(sorted_arr_ptr + mid)
        if mid_val < key:
            lo = mid + 1
        else:
            hi = mid
    return lo

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [1, 2]
    ],
    key=["n_lineitem"],
    reset_to_zero=["totals_ptr", "present_ptr"],
)
@triton.jit
def _q15_kernel(
    l_suppkey_ptr, l_price_ptr, l_disc_ptr, l_shipdate_ptr,
    s_suppkey_sorted_ptr, pos_out_ptr,
    shipdate_lo, shipdate_hi, n_lineitem, n_supplier,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_lineitem
    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=shipdate_hi)
    keep_date = (shipdate >= shipdate_lo) & (shipdate < shipdate_hi)
    price = tl.load(l_price_ptr + offs, mask=keep_date, other=0.0)
    disc = tl.load(l_disc_ptr + offs, mask=keep_date, other=0.0)
    revenue = tl.where(keep_date, price * (1.0 - disc), 0.0)
    suppkey = tl.load(l_suppkey_ptr + offs, mask=keep_date, other=-1)

    # Binary search for position in sorted supplier keys
    pos = n_supplier
    if keep_date & mask:
        pos = _q15_search_kernel(suppkey, s_suppkey_sorted_ptr, n_supplier, BLOCK_SIZE)

    in_table = (pos < n_supplier) & (tl.load(s_suppkey_sorted_ptr + pos, mask=(pos < n_supplier), other=-1) == suppkey)
    final_pos = tl.where(keep_date & mask & in_table, pos, n_supplier)
    tl.store(pos_out_ptr + offs, final_pos, mask=mask & (final_pos < n_supplier))

    # Atomically update totals
    block_rev = tl.where(keep_date & mask & in_table, revenue, 0.0)
    if final_pos < n_supplier:
        tl.atomic_add(totals_ptr + final_pos, block_rev, mask=mask)
        tl.atomic_add(present_ptr + final_pos, 1, mask=mask)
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

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1996-01-01",
    shipdate_hi: str = "1996-04-01",
    fusion: bool = True,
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
    Uses a fused Triton kernel with binary search to perform filter, project, and group-by
    aggregation in a single pass over lineitem while handling supplier existence check.
    Params:
      tables (dict[str, cudf.DataFrame]): dictionary containing 'lineitem' and 'supplier' tables
      shipdate_lo (str): inclusive lower bound shipdate in YYYY-MM-DD format
      shipdate_hi (str): exclusive upper bound shipdate in YYYY-MM-DD format
      fusion (bool): whether to use the fused Triton path (default True)
    """
    df_line = tables["lineitem"]
    df_supp = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_suppkey_t = torch.as_tensor(df_line["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_line["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_line["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_t = torch.as_tensor(((df_line["l_shipdate"].astype("int64") // 86400)).to_cupy(), dtype=torch.int32)
    s_suppkey_t = torch.as_tensor(df_supp["s_suppkey"].to_cupy(), dtype=torch.int64)

    n_line = l_price_t.numel()
    n_supp = s_suppkey_t.numel()

    if fusion:
        s_suppkey_sorted_t, sort_idx_t = torch.sort(s_suppkey_t)
        totals_sorted_t = torch.zeros(n_supp, dtype=torch.float64, device=s_suppkey_t.device)
        present_sorted_t = torch.zeros(n_supp, dtype=torch.int32, device=s_suppkey_t.device)
        pos_out = torch.zeros(n_line, dtype=torch.int64, device=s_suppkey_t.device)

        grid = lambda meta: (triton.cdiv(n_line, meta["BLOCK_SIZE"]),)
        _K._q15_kernel[grid](
            l_suppkey_t, l_price_t, l_disc_t, l_shipdate_t,
            s_suppkey_sorted_t, pos_out,
            shipdate_lo_days, shipdate_hi_days,
            n_line, n_supp,
        )

        present_t = torch.zeros(n_supp, dtype=torch.bool, device=s_suppkey_t.device)
        present_sorted_t = torch.zeros(n_supp, dtype=torch.int32, device=s_suppkey_t.device)

        # Aggregate positions
        for i in range(n_line):
            p = pos_out[i]
            if p.item() < n_supp:
                present_sorted_t[p] = 1
                totals_sorted_t[p] += torch.tensor(revenue.item(), dtype=torch.float64, device=totals_sorted_t.device)

        present_t[sort_idx_t] = present_sorted_t > 0
        totals_t = torch.empty_like(totals_sorted_t)
        totals_t[sort_idx_t] = totals_sorted_t
        valid_mask_t = present_t
        totals_t = torch.where(valid_mask_t, totals_t, torch.tensor(-1.0, dtype=torch.float64, device=totals_t.device))

        max_revenue_t = torch.max(totals_t).item()
        sel_mask_t = valid_mask_t & (totals_t == max_revenue_t)
        sel_idx_t = torch.nonzero(sel_mask_t, as_tuple=False).squeeze(1)
        sel_keys_t = s_suppkey_t[sel_idx_t]
        order_t = torch.argsort(sel_keys_t)
        sel_idx_t = sel_idx_t[order_t]
    else:
        mask_t = (l_shipdate_t >= shipdate_lo_days) & (l_shipdate_t < shipdate_hi_days)
        suppkey_f = l_suppkey_t[mask_t]
        revenue_f = l_price_t[mask_t] * (1.0 - l_disc_t[mask_t])
        s_suppkey_sorted_t, sort_idx_t = torch.sort(s_suppkey_t)
        pos = torch.searchsorted(s_suppkey_sorted_t, suppkey_f)
        valid = (pos < s_suppkey_sorted_t.numel()) & (s_suppkey_sorted_t[pos.clamp(max=s_suppkey_sorted_t.numel() - 1)] == suppkey_f)
        pos = pos[valid]
        revenue_f = revenue_f[valid]
        n_sup = s_suppkey_t.numel()
        totals_sorted_t = torch.zeros(n_sup, dtype=torch.float64, device=s_suppkey_t.device)
        totals_sorted_t.scatter_add_(0, pos, revenue_f)
        totals_t = torch.empty_like(totals_sorted_t)
        totals_t[sort_idx_t] = totals_sorted_t
        present_sorted_t = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey_t.device)
        present_sorted_t.scatter_(0, pos, torch.ones_like(pos, dtype=torch.bool))
        present_t = torch.empty_like(present_sorted_t)
        present_t[sort_idx_t] = present_sorted_t
        present_t = present_t
        totals_t = totals_t
        max_revenue_t = totals_t[present_t].max().item()
        sel_mask_t = present_t & (totals_t == max_revenue_t)
        sel_idx_t = torch.nonzero(sel_mask_t, as_tuple=False).squeeze(1)
        sel_keys_t = s_suppkey_t[sel_idx_t]
        order_t = torch.argsort(sel_keys_t)
        sel_idx_t = sel_idx_t[order_t]

    supplier_sel = df_supp.iloc[cudf.Series(sel_idx_t)].reset_index(drop=True)
    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(totals_t[sel_idx_t]),
    })
