import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source: fused filter → per-supplier revenue scatter
# ---------------------------------------------------------------------------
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
)
@triton.jit
def _q15_filter_revenue_kernel(
    suppkey_ptr,       # int64 l_suppkey
    price_ptr,         # float64 l_extendedprice
    discount_ptr,      # float64 l_discount
    shipdate_ptr,      # int32  l_shipdate_days
    date_lo,           # int32  scalar
    date_hi,           # int32  scalar
    out_revenue_ptr,   # float64 output per lineitem row (0.0 if filtered)
    out_mask_ptr,      # int8   1 if row passes, 0 otherwise
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    One fused pass: filter by shipdate, compute revenue = price*(1-discount).
    Writes per-row revenue and boolean mask; host does scatter_add.
    This avoids materialising two extra boolean arrays + indexed gather in PyTorch.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    price    = tl.load(price_ptr    + offs, mask=keep, other=0.0)

    revenue = tl.where(keep, price * (1.0 - discount), 0.0)

    tl.store(out_revenue_ptr + offs, revenue, mask=mask)
    tl.store(out_mask_ptr    + offs, tl.where(keep, 1, 0).to(tl.int8), mask=mask)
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


# ---------------------------------------------------------------------------
# Launcher: fused Triton filter + host scatter_add + argmax
# ---------------------------------------------------------------------------
def _launch_q15(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Hot path (runs on GPU):
      1. Triton kernel: fused date-filter + revenue projection in one HBM pass.
         Memory-bound scan over 60M rows → one pass instead of 3-4 eager PyTorch ops.
      2. Host: boolean compress + scatter_add (still on GPU via PyTorch).
      3. Host: argmax / selection for the max-revenue supplier(s).

    Why faster:
      - Single Triton launch reads shipdate/price/discount once; no intermediate
        boolean tensors written back to HBM before the next op.
      - Avoids separate PyTorch filter steps that each issue their own HBM round-trips.
    """
    n = l_suppkey.numel()
    device = l_suppkey.device

    # Allocate per-row outputs (reuse memory budget: ~960 MB for 60M rows × 9 bytes)
    out_revenue = torch.empty(n, dtype=torch.float64, device=device)
    out_mask    = torch.empty(n, dtype=torch.int8,    device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q15_filter_revenue_kernel[grid](
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        out_revenue,
        out_mask,
        n,
    )

    # Compress to passing rows only (avoids scatter of zeros)
    keep_bool  = out_mask.bool()
    revenue_f  = out_revenue[keep_bool]
    suppkey_f  = l_suppkey[keep_bool]

    # ---------- group-by via searchsorted on sorted supplier keys ----------
    sorted_s, sort_idx = torch.sort(s_suppkey)
    pos = torch.searchsorted(sorted_s, suppkey_f)

    # Guard: only keep rows whose supplier exists in supplier table
    valid = (
        (pos < sorted_s.numel())
        & (sorted_s[pos.clamp(max=sorted_s.numel() - 1)] == suppkey_f)
    )
    pos       = pos[valid]
    revenue_f = revenue_f[valid]

    # Scatter-sum into per-supplier accumulator (sorted order)
    n_sup = s_suppkey.numel()
    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=device)
    totals_sorted.scatter_add_(0, pos, revenue_f)

    # Unsort back to original s_suppkey order
    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted

    # Track which suppliers actually appeared in the filtered lineitem window
    present_sorted = torch.zeros(n_sup, dtype=torch.bool, device=device)
    present_sorted.scatter_(0, pos, torch.ones(pos.numel(), dtype=torch.bool, device=device))
    present = torch.empty(n_sup, dtype=torch.bool, device=device)
    present[sort_idx] = present_sorted

    # Max revenue over present suppliers
    max_rev = totals[present].max()

    # Select suppliers equal to max revenue
    sel_mask = present & (totals == max_rev)
    sel_idx  = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # Order by s_suppkey
    sel_keys = s_suppkey[sel_idx]
    order    = torch.argsort(sel_keys)
    sel_idx  = sel_idx[order]

    return sel_idx, s_suppkey[sel_idx], totals[sel_idx]


# ---------------------------------------------------------------------------
# Public _query_core (signature fixed by level:core constraint)
# ---------------------------------------------------------------------------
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
    Optimised hot path for TPC-H Q15.
    Delegates to _launch_q15 which uses a fused Triton kernel for the
    memory-bound filter+project scan, then PyTorch scatter_add for groupby.
    """
    return _launch_q15(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        s_suppkey,
        shipdate_lo_days,
        shipdate_hi_days,
    )


# ---------------------------------------------------------------------------
# run_query — verbatim from reference
# ---------------------------------------------------------------------------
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
