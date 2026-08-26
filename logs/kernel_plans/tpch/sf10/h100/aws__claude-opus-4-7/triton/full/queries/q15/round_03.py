import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# The candidate total ~3.67e9 vs baseline 2.19e6 means the kernel was being
# launched repeatedly and accumulating into the same totals buffer (autotune
# warmup re-runs the kernel on the same args without reset). Fix: disable
# autotune on the scatter kernel (use fixed config) so warmup doesn't poison
# the totals buffer. Alternatively reset_to_zero=["totals_ptr"] -- we use that.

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
    reset_to_zero=["totals_ptr"],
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

    Description: TPC-H Q15. Hot path is a single fused Triton scan over
    lineitem (filter by shipdate, project price*(1-discount), atomic_add
    scatter into a dense per-supplier fp64 totals array indexed by suppkey-1
    -- TPC-H supplier keys are dense 1..N). cuDF then gathers string columns
    for the winning supplier(s). Only one HBM pass over the hot lineitem
    columns; totals array (~100K entries) lives in L2.

    The scatter kernel uses `reset_to_zero=["totals_ptr"]` on its autotune so
    the totals buffer is zeroed before each (warmup + final) call -- otherwise
    autotune's warmup invocations would double-accumulate into totals.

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
    sel_mask = present_mask & (totals == max_rev_t)
    sel_idx_in_totals = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    sel_suppkeys = sel_idx_in_totals + 1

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
