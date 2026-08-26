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
    key=["n_elements"],
)
@triton.jit
def _q15_revenue_kernel(
    suppkey_ptr, price_ptr, discount_ptr, shipdate_ptr,
    date_lo, date_hi,
    totals_ptr, n_suppliers,
    n_elements,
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
    rev = price * (1.0 - discount)
    idx = suppkey - 1
    valid = keep & (idx >= 0) & (idx < n_suppliers)
    tl.atomic_add(totals_ptr + idx, tl.where(valid, rev, 0.0), mask=valid)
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

    Description: TPC-H Q15. Single fused Triton scan over lineitem (filter by
    shipdate, project revenue = price*(1-discount), scatter atomic_add into a
    dense per-supplier fp64 totals array indexed by suppkey-1). cuDF handles
    the small supplier-side gather of strings. Totals array is small (~100K
    entries) and easily fits L2; only one HBM pass over hot lineitem columns.

    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    s_suppkey = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    device = l_price.device
    n = l_price.numel()

    n_suppliers = int(s_suppkey.max().item())
    totals = torch.zeros(n_suppliers, dtype=torch.float64, device=device)

    grid1 = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q15_revenue_kernel[grid1](
        l_suppkey, l_price, l_disc, l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days,
        totals, n_suppliers,
        n,
    )

    # Find max revenue. Compute over "present" suppliers only (revenue > 0).
    # Use a mask so suppliers absent from the window (totals==0) are excluded;
    # in this query revenues are always > 0 when present, so this is equivalent
    # to the reference's `present` semantics.
    present_mask = totals > 0.0
    if not bool(present_mask.any().item()):
        return cudf.DataFrame({
            "s_suppkey": cudf.Series([], dtype="int64"),
            "s_name": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "total_revenue": cudf.Series([], dtype="float64"),
        })

    max_rev_t = totals[present_mask].max()

    # Tie-tolerant equality (TPC-H Q15 typically has a unique max, but match ref).
    sel_mask = present_mask & (totals == max_rev_t)
    sel_idx_in_totals = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    sel_suppkeys = sel_idx_in_totals + 1  # dense mapping: index i -> suppkey i+1

    # Map suppkey -> df_supplier row. s_suppkey is unique but not guaranteed sorted.
    sorted_s, sort_idx = torch.sort(s_suppkey)
    pos = torch.searchsorted(sorted_s, sel_suppkeys)
    supplier_rows = sort_idx[pos]

    order = torch.argsort(sel_suppkeys)
    supplier_rows = supplier_rows[order]
    sel_revenue = totals[sel_idx_in_totals[order]]

    supplier_rows_series = cudf.Series(supplier_rows)
    supplier_sel = df_supplier.iloc[supplier_rows_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_revenue),
    })
