import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements", "n_sup"],
)
@triton.jit
def _q15_scatter_kernel(
    suppkey_ptr, price_ptr, discount_ptr, shipdate_ptr,
    sorted_s_ptr, totals_ptr, present_ptr,
    date_lo, date_hi, n_elements, n_sup,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    suppkey = tl.load(suppkey_ptr + offs, mask=keep, other=0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    revenue = price * (1.0 - discount)

    # Binary search for suppkey in sorted_s_ptr (length n_sup)
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], n_sup, dtype=tl.int64)
    # log2(100000) ~ 17, use 32 iterations to be safe
    for _ in tl.static_range(0, 32):
        mid = (lo + hi) // 2
        mid_safe = tl.where(mid < n_sup, mid, 0)
        v = tl.load(sorted_s_ptr + mid_safe, mask=(mid < n_sup), other=0)
        cond = v < suppkey
        lo = tl.where(cond, mid + 1, lo)
        hi = tl.where(cond, hi, mid)

    pos = lo
    pos_safe = tl.where(pos < n_sup, pos, 0)
    found_v = tl.load(sorted_s_ptr + pos_safe, mask=(pos < n_sup) & keep, other=0)
    valid = keep & (pos < n_sup) & (found_v == suppkey)

    # Scatter add revenue and mark present
    tl.atomic_add(totals_ptr + pos_safe, tl.where(valid, revenue, 0.0), mask=valid)
    tl.atomic_max(present_ptr + pos_safe, tl.where(valid, 1, 0), mask=valid)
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


def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Triton fused filter + binary-search probe + scatter-add over per-supplier
    revenue. One kernel pass over lineitem replaces the multi-pass eager
    sequence (mask, gather, sort+searchsorted, scatter, etc.).

    Runs on GPU via Triton. Faster because:
      * Single fused kernel: filter → revenue → probe → atomic_add (memory-bound win).
      * Binary search inline against sorted supplier keys (only 100k entries → fits L2).
      * Avoids materializing intermediate filtered tensors.
    """
    device = l_suppkey.device
    n = l_suppkey.numel()
    n_sup = s_suppkey.numel()

    # Sort supplier keys for binary search
    sorted_s, sort_idx = torch.sort(s_suppkey)
    sorted_s = sorted_s.contiguous()

    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=device)
    present_sorted = torch.zeros(n_sup, dtype=torch.int32, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q15_scatter_kernel[grid](
        l_suppkey, l_extendedprice, l_discount, l_shipdate_days,
        sorted_s, totals_sorted, present_sorted,
        int(shipdate_lo_days), int(shipdate_hi_days), n, n_sup,
    )

    # Unsort back to original supplier order
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted
    present = torch.zeros(n_sup, dtype=torch.bool, device=device)
    present[sort_idx] = present_sorted.to(torch.bool)

    # Max revenue over present suppliers
    if present.any():
        max_rev = totals[present].max()
    else:
        max_rev = torch.zeros(1, dtype=torch.float64, device=device).squeeze()

    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]

    return sel_idx, s_suppkey[sel_idx], totals[sel_idx]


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

    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
