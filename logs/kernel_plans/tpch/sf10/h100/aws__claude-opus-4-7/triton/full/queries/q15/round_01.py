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
    # supplier keys are 1..n_suppliers in TPC-H (dense). Index = suppkey - 1.
    idx = suppkey - 1
    valid = keep & (idx >= 0) & (idx < n_suppliers)
    tl.atomic_add(totals_ptr + idx, tl.where(valid, rev, 0.0), mask=valid)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_suppliers"],
    reset_to_zero=["max_ptr"],
)
@triton.jit
def _q15_max_kernel(
    totals_ptr, max_ptr, n_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_suppliers
    vals = tl.load(totals_ptr + offs, mask=mask, other=0.0)
    # only consider suppliers with revenue > 0 (present)
    block_max = tl.max(tl.where(mask & (vals > 0.0), vals, 0.0))
    # atomic max on float64 via CAS loop is awkward; use bit-trick on uint64.
    # Simpler: write block_max to scratch slot then host reduces. But we want a single max.
    # Use atomic_max on int64 reinterpretation valid for non-negative doubles.
    bm_i = block_max.to(tl.uint64, bitcast=True)
    tl.atomic_max(max_ptr, bm_i)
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

    Description: TPC-H Q15. Hot path is a single fused Triton scan over lineitem
    (filter by shipdate, project revenue, atomic_add scatter into a per-supplier
    accumulator indexed directly by suppkey-1 since TPC-H supplier keys are dense
    1..N). cuDF handles the small supplier-side gather (strings/phone) once we
    know the winning supplier indices. Only one HBM pass over lineitem hot
    columns (suppkey, price, discount, shipdate); totals live in a small
    n_suppliers fp64 array, easily resident in L2.

    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Tensorize lineitem hot columns
    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    s_suppkey = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    device = l_price.device
    n = l_price.numel()

    # TPC-H supplier keys are dense [1, n_suppliers]. Use s_suppkey.max() as bound to be safe.
    n_suppliers = int(s_suppkey.max().item())
    totals = torch.zeros(n_suppliers, dtype=torch.float64, device=device)

    grid1 = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q15_revenue_kernel[grid1](
        l_suppkey, l_price, l_disc, l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days,
        totals, n_suppliers,
        n,
    )

    # Find max revenue (only over present suppliers, i.e. > 0).
    # All revenues are non-negative, so torch.max is fine and simple.
    max_rev_t = totals.max()
    max_rev = float(max_rev_t.item())

    if max_rev <= 0.0:
        # No rows in window — empty result.
        return cudf.DataFrame({
            "s_suppkey": cudf.Series([], dtype="int64"),
            "s_name": cudf.Series([], dtype="object"),
            "s_address": cudf.Series([], dtype="object"),
            "s_phone": cudf.Series([], dtype="object"),
            "total_revenue": cudf.Series([], dtype="float64"),
        })

    # Suppliers tied at max revenue. Index in totals is suppkey-1.
    sel_mask = totals == max_rev_t
    sel_idx_in_totals = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)  # 0-based supp index
    sel_suppkeys = sel_idx_in_totals + 1  # actual suppkey values

    # Map suppkey -> row index in df_supplier. Since s_suppkey is unique 1..N but
    # not guaranteed sorted in the dataframe, build an index via searchsorted.
    sorted_s, sort_idx = torch.sort(s_suppkey)
    pos = torch.searchsorted(sorted_s, sel_suppkeys)
    supplier_rows = sort_idx[pos]  # row index into df_supplier

    # Order final result by s_suppkey
    order = torch.argsort(sel_suppkeys)
    supplier_rows = supplier_rows[order]
    sel_suppkeys_sorted = sel_suppkeys[order]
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
