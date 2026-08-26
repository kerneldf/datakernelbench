import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton  # for triton.cdiv

# ----------------------------------------------------------------------
# Triton kernel source (written to a temporary file and loaded at import)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# Compute per‑row revenue with filtering.
#   price_ptr, discount_ptr, shipdate_ptr : input columns
#   pos_ptr                               : supplier index for each row
#   sup_mask_ptr                          : 0/1 mask indicating supplier exists
#   out_rev_ptr                           : output revenue array (float64)
#   date_lo, date_hi                      : shipdate window scalars (int32)
@triton.jit
def _q15_revenue_kernel(
    price_ptr,          # float64 *
    discount_ptr,       # float64 *
    shipdate_ptr,       # int32 *
    sup_mask_ptr,       # uint8 *
    out_rev_ptr,        # float64 *
    date_lo,            # int32 scalar
    date_hi,            # int32 scalar
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_range = offs < n_elements

    # Load masks
    sup_ok = tl.load(sup_mask_ptr + offs, mask=in_range, other=0).to(tl.int1)

    # Load shipdate and apply date window
    shipdate = tl.load(shipdate_ptr + offs, mask=in_range, other=date_hi)
    date_ok = (shipdate >= date_lo) & (shipdate < date_hi)

    keep = in_range & sup_ok & date_ok

    # Load price and discount for all rows (masked loads avoid extra traffic)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)

    # revenue = price * (1 - discount) for kept rows, else 0
    revenue = tl.where(keep, price * (1.0 - discount), 0.0)

    # Store result
    tl.store(out_rev_ptr + offs, revenue, mask=in_range)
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

_K = _load_kernels()  # provides _q15_revenue_kernel

def _launch_revenue(
    price: torch.Tensor,
    discount: torch.Tensor,
    shipdate: torch.Tensor,
    sup_mask: torch.Tensor,
    out_rev: torch.Tensor,
    date_lo: int,
    date_hi: int,
) -> None:
    """
    Launch the fused Triton kernel that filters rows and computes per‑row revenue.
    The result is written to `out_rev` (same length as input), with zeros for
    rows that do not satisfy the predicates.
    """
    n = price.numel()
    BLOCK_SIZE = 4096  # fixed size tuned for H100
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _K._q15_revenue_kernel[grid](
        price,
        discount,
        shipdate,
        sup_mask,
        out_rev,
        date_lo,
        date_hi,
        n,
        BLOCK_SIZE=BLOCK_SIZE,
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

    The heavy work (filtering and revenue calculation) is performed by a
    single Triton kernel that writes a dense revenue vector.  A subsequent
    torch.scatter_add aggregates the per‑supplier totals, which is highly
    optimized in torch and avoids atomic contention inside the kernel.
    """
    # --------------------------------------------------------------
    # 1. Sort supplier keys and map each lineitem row to a supplier index.
    # --------------------------------------------------------------
    sorted_supp, sort_idx = torch.sort(s_suppkey)
    n_sup = s_suppkey.numel()
    pos = torch.searchsorted(sorted_supp, l_suppkey)

    # --------------------------------------------------------------
    # 2. Supplier‑existence mask (join condition).
    # --------------------------------------------------------------
    sup_exists = (pos < n_sup) & (sorted_supp[pos.clamp(max=n_sup - 1)] == l_suppkey)
    sup_mask = sup_exists.to(torch.uint8)  # 0/1 mask for Triton

    # --------------------------------------------------------------
    # 3. Allocate output revenue buffer (float64).
    # --------------------------------------------------------------
    revenue_buf = torch.empty_like(l_extendedprice, dtype=torch.float64)

    # --------------------------------------------------------------
    # 4. Launch fused kernel to compute filtered revenue.
    # --------------------------------------------------------------
    _launch_revenue(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        sup_mask,
        revenue_buf,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # --------------------------------------------------------------
    # 5. Allocate per‑supplier accumulator (float64) in sorted order.
    # --------------------------------------------------------------
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=l_suppkey.device)

    # --------------------------------------------------------------
    # 6. Aggregate revenues per supplier using torch.scatter_add (efficient).
    # --------------------------------------------------------------
    totals_sorted.scatter_add_(0, pos, revenue_buf)

    # --------------------------------------------------------------
    # 7. Unsort back to original supplier order.
    # --------------------------------------------------------------
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted

    # --------------------------------------------------------------
    # 8. Determine which suppliers have non‑zero revenue.
    # --------------------------------------------------------------
    present = totals != 0.0

    # --------------------------------------------------------------
    # 9. Find the maximum revenue among present suppliers.
    # --------------------------------------------------------------
    max_rev = totals[present].max()

    # --------------------------------------------------------------
    # 10. Select suppliers whose revenue equals the maximum.
    # --------------------------------------------------------------
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # --------------------------------------------------------------
    # 11. Order selected suppliers by supplier key.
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
