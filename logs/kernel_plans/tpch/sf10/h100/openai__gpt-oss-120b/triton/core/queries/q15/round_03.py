import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton  # for triton.cdiv in launch grid

# ----------------------------------------------------------------------
# Triton kernel source (written to a temporary file and loaded at import)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# This kernel fuses:
#   * date filtering
#   * supplier‑existence mask (provided by host)
#   * revenue computation: price * (1 - discount)
#   * atomic scatter‑add into per‑supplier totals.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
    reset_to_zero=[],
)
@triton.jit
def _q15_scatter_kernel(
    price_ptr,          # float64 *
    discount_ptr,       # float64 *
    pos_ptr,            # int64 *
    sup_mask_ptr,       # uint8 *
    shipdate_ptr,       # int32 *
    date_lo,            # int32 scalar
    date_hi,            # int32 scalar
    totals_ptr,         # float64 *
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_range = offs < n_elements

    # Load supplier‑existence mask (0/1)
    sup_ok = tl.load(sup_mask_ptr + offs, mask=in_range, other=0).to(tl.int1)

    # Load shipdate and apply date window
    shipdate = tl.load(shipdate_ptr + offs, mask=in_range, other=date_hi)
    date_ok = (shipdate >= date_lo) & (shipdate < date_hi)

    # Overall keep flag
    keep = in_range & sup_ok & date_ok

    # Load position (supplier index) for rows we keep
    pos = tl.load(pos_ptr + offs, mask=keep, other=0)

    # Load price & discount for kept rows
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)

    # Revenue = price * (1 - discount)
    revenue = price * (1.0 - discount)

    # Scatter‑add into per‑supplier total
    tl.atomic_add(totals_ptr + pos, revenue)
'''

def _load_kernels():
    """Write the kernel source to a temporary file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path = os.path.join(tmpdir, "_q15_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q15_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()  # exposes _q15_scatter_kernel

def _launch_scatter(
    price: torch.Tensor,
    discount: torch.Tensor,
    pos: torch.Tensor,
    sup_mask: torch.Tensor,
    shipdate: torch.Tensor,
    date_lo: int,
    date_hi: int,
    totals: torch.Tensor,
) -> None:
    """
    Launch the fused Triton kernel that applies the date window,
    computes revenue, and atomically scatters it into per‑supplier totals.
    """
    n = price.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q15_scatter_kernel[grid](
        price,
        discount,
        pos,
        sup_mask,
        shipdate,
        date_lo,
        date_hi,
        totals,
        n,
    )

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
    Core GPU compute for TPC‑H Q15.

    The heavy work (filtering, revenue computation, per‑supplier
    aggregation) is performed by a single Triton kernel, reducing
    memory traffic compared with the reference multi‑kernel approach.
    """
    # --------------------------------------------------------------
    # 1. Sort supplier keys and map each lineitem row to a supplier index.
    # --------------------------------------------------------------
    sorted_supp, sort_idx = torch.sort(s_suppkey)
    n_sup = s_suppkey.numel()
    pos = torch.searchsorted(sorted_supp, l_suppkey)

    # --------------------------------------------------------------
    # 2. Build a mask indicating whether the supplier exists in the
    #    supplier table (required for the join).
    # --------------------------------------------------------------
    sup_exists = (pos < n_sup) & (sorted_supp[pos.clamp(max=n_sup - 1)] == l_suppkey)
    sup_mask = sup_exists.to(torch.uint8)  # 0/1 uint8 mask for Triton

    # --------------------------------------------------------------
    # 3. Allocate per‑supplier accumulator (float64) in the sorted order.
    # --------------------------------------------------------------
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=l_suppkey.device)

    # --------------------------------------------------------------
    # 4. Launch fused kernel to compute revenue and scatter‑add.
    # --------------------------------------------------------------
    _launch_scatter(
        l_extendedprice,
        l_discount,
        pos,
        sup_mask,
        l_shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        totals_sorted,
    )

    # --------------------------------------------------------------
    # 5. Unsort back to the original supplier order.
    # --------------------------------------------------------------
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted

    # --------------------------------------------------------------
    # 6. Determine which suppliers actually contributed revenue.
    # --------------------------------------------------------------
    present = totals != 0.0

    # --------------------------------------------------------------
    # 7. Find the maximum revenue among present suppliers.
    # --------------------------------------------------------------
    max_rev = totals[present].max()

    # --------------------------------------------------------------
    # 8. Select all suppliers whose revenue equals the max.
    # --------------------------------------------------------------
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # --------------------------------------------------------------
    # 9. Order selected suppliers by supplier key.
    # --------------------------------------------------------------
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

    # Gather the supplier string columns using the computed indices
    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
