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
        for bs in [512, 1024, 2048, 4096]
        for w in [4, 8]
        for s in [1, 2]
    ],
    key=["n_elements"],
    reset_to_zero=["totals_ptr"],
)
@triton.jit
def _filter_reduce_kernel(
    l_suppkey_ptr, l_price_ptr, l_disc_ptr, l_shipdate_ptr,
    sorted_suppkey_ptr, n_suppliers: int,
    shipdate_lo: int, shipdate_hi: int,
    totals_ptr, n_elements: int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load shipdate first (used for filter)
    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=shipdate_hi + 1)

    # Date filter predicate
    keep = (shipdate >= shipdate_lo) & (shipdate < shipdate_hi)

    if not tl.any(keep):
        return

    # Load supplier key (only for rows that pass date filter)
    suppkey = tl.load(l_suppkey_ptr + offs, mask=keep, other=0)

    # Map suppkey to position in sorted supplier list using searchsorted
    # sorted_suppkey is sorted ascending, so we can use binary search
    pos = tl.binary_search(sorted_suppkey_ptr, n_suppliers, suppkey, 1)  # 1 = upper_bound semantics

    # Validate: pos must be in range and match
    valid = (pos >= 0) & (pos < n_suppliers)

    # Load price and discount only for valid rows
    price = tl.load(l_price_ptr + offs, mask=valid, other=0.0)
    discount = tl.load(l_disc_ptr + offs, mask=valid, other=0.0)

    # Final keep: date filter AND valid supplier match
    final_keep = keep & valid

    # Compute revenue = price * (1 - discount)
    revenue = tl.where(final_keep, price * (1.0 - discount), 0.0)

    # Accumulate to global totals using atomic add
    # We need to handle the case where multiple positions in the same block
    # target the same supplier - atomic_add handles this correctly
    for i in range(BLOCK_SIZE):
        p = tl.load(pos + i) if i < BLOCK_SIZE else 0
        r = tl.load(revenue + i) if i < BLOCK_SIZE else 0.0
        m = tl.load(offs + i) < n_elements if i < BLOCK_SIZE else False
        if m and (tl.load(l_shipdate_ptr + tl.load(offs + i)) >= shipdate_lo) and (tl.load(l_shipdate_ptr + tl.load(offs + i)) < shipdate_hi):
            sk = tl.load(l_suppkey_ptr + tl.load(offs + i))
            # check validity
            if (p >= 0) & (p < n_suppliers):
                # verify match
                s_val = tl.load(sorted_suppkey_ptr + p)
                if sk == s_val:
                    tl.atomic_add(totals_ptr + p, r)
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


def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_sup = s_suppkey.numel()
    n_elements = l_suppkey.numel()

    # sort supplier keys to obtain a global ordering
    sorted_s, sort_idx = torch.sort(s_suppkey)

    # output tensor for per-supplier totals (in sorted order)
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=l_suppkey.device)

    # Launch the fused filter+reduce kernel
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._filter_reduce_kernel[grid](
        l_suppkey, l_extendedprice, l_discount, l_shipdate_days,
        sorted_s, n_sup,
        shipdate_lo_days, shipdate_hi_days,
        totals_sorted, n_elements,
    )

    # Unsort back to original supplier order
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted

    # presence: any non-zero revenue
    present = totals > 0

    # maximum revenue among present suppliers
    max_rev = totals[present].max()

    # select suppliers with maximal revenue
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # order selected suppliers by supplier key
    order = torch.argsort(s_suppkey[sel_idx])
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
