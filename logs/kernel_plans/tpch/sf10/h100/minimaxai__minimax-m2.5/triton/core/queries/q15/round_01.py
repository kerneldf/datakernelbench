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
        for bs in [512, 1024, 2048]
        for w in [4, 8]
        for s in [1, 2]
    ],
    key=["n_filtered"],
    reset_to_zero=["output_ptr"],
)
@triton.jit
def _accumulate_kernel(pos_ptr, revenue_ptr, output_ptr, n_filtered: int, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_filtered
    pos = tl.load(pos_ptr + offs, mask=mask, other=0)
    rev = tl.load(revenue_ptr + offs, mask=mask, other=0.0)
    # atomic add revenue to the supplier total
    tl.atomic_add(output_ptr + pos, rev)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _accumulate(pos: torch.Tensor, revenue: torch.Tensor, output: torch.Tensor) -> None:
    """Accumulate revenue into per‑supplier totals using a fused Triton kernel."""
    n_filtered = pos.numel()
    if n_filtered == 0:
        # nothing to do; output already zero
        return
    grid = lambda meta: (triton.cdiv(n_filtered, meta["BLOCK_SIZE"]),)
    _K._accumulate_kernel[grid](pos, revenue, output, n_filtered)


def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # number of suppliers
    n_sup = s_suppkey.numel()

    # sort supplier keys to obtain a global ordering
    sorted_s, sort_idx = torch.sort(s_suppkey)

    # map each lineitem supplier key to a position in the sorted supplier list
    pos = torch.searchsorted(sorted_s, l_suppkey)
    # clamp index to avoid out‑of‑bounds when indexing sorted_s
    pos_clamped = pos.clamp(max=n_sup - 1)
    # only keep rows whose supplier actually exists in the supplier table
    valid = (pos < n_sup) & (sorted_s[pos_clamped] == l_suppkey)

    # filter by ship date window
    date_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)

    # combined mask: date filter AND supplier existence
    mask = date_mask & valid

    # extract the supplier positions and revenue for the filtered rows
    pos_f = pos[mask]
    revenue_f = (l_extendedprice * (1.0 - l_discount))[mask]

    # per‑supplier totals in sorted supplier order
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=l_suppkey.device)

    # accumulate using the Triton kernel
    _accumulate(pos_f, revenue_f, totals_sorted)

    # unsort back to the original supplier order
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted

    # presence = any non‑zero revenue (revenue is always > 0 for valid rows)
    present = totals > 0

    # maximum revenue among present suppliers
    max_rev = totals[present].max()

    # select suppliers with maximal revenue
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # order selected suppliers by supplier key
    order = torch.argsort(s_suppkey[sel_idx])
    sel_idx = sel_idx[order]

    # return indices, keys and totals for the selected suppliers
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
