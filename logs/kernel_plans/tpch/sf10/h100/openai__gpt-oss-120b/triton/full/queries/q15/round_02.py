import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ----------------------------------------------------------------------
# Triton kernel source (written to a temporary file at import time)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# Single configuration tuned for H100: large block, 8 warps, 2 stages
@triton.jit
def _q15_kernel(
    suppkey_ptr, price_ptr, disc_ptr, shipdate_ptr,
    date_lo, date_hi,
    idx_map_ptr,
    totals_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load shipdate and apply date filter
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=0)
    keep_date = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    # Load supplier key and map to dense index
    suppkey = tl.load(suppkey_ptr + offs, mask=keep_date, other=0)
    idx = tl.load(idx_map_ptr + suppkey, mask=keep_date, other=-1)
    valid = keep_date & (idx != -1)

    # Load price & discount for valid rows only
    price = tl.load(price_ptr + offs, mask=valid, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=valid, other=0.0)

    # Compute revenue and atomically accumulate per supplier
    revenue = price * (1.0 - disc)
    tl.atomic_add(totals_ptr + idx, revenue)
'''

def _load_kernels():
    """Write the Triton source to a temporary file and import it."""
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


def _launch_q15(
    l_suppkey: torch.Tensor,
    l_price: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_lo: int,
    shipdate_hi: int,
    idx_map: torch.Tensor,
    totals: torch.Tensor,
) -> None:
    """Launch the fused kernel that filters, projects and aggregates."""
    n = l_suppkey.numel()
    # Fixed block size tuned for H100; no autotuning to avoid compile overhead.
    BLOCK_SIZE = 8192
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _K._q15_kernel[grid](
        l_suppkey,
        l_price,
        l_discount,
        l_shipdate_days,
        shipdate_lo,
        shipdate_hi,
        idx_map,
        totals,
        n,
        BLOCK_SIZE,
    )


def _query_core(
    l_suppkey: torch.Tensor,
    l_price: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo: int,
    shipdate_hi: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the Triton kernel that computes per‑supplier revenue for the given
    ship‑date window, then selects the supplier(s) with the highest revenue.
    All heavy work (filter, projection, group‑by reduction) is performed in a
    single kernel launch, eliminating multiple cuDF scans and reducing HBM
    traffic.
    """
    device = l_suppkey.device
    n_sup = s_suppkey.numel()

    # ------------------------------------------------------------------
    # Build a dense mapping from supplier key → dense index (0…n_sup‑1)
    # ------------------------------------------------------------------
    max_key = int(s_suppkey.max().item())
    idx_map = torch.full((max_key + 1,), -1, dtype=torch.int32, device=device)
    idx_map[s_suppkey] = torch.arange(n_sup, dtype=torch.int32, device=device)

    # ------------------------------------------------------------------
    # Allocate per‑supplier accumulator (fp64)
    # ------------------------------------------------------------------
    totals = torch.zeros(n_sup, dtype=torch.float64, device=device)

    # ------------------------------------------------------------------
    # Execute the fused kernel
    # ------------------------------------------------------------------
    _launch_q15(
        l_suppkey,
        l_price,
        l_discount,
        l_shipdate_days,
        shipdate_lo,
        shipdate_hi,
        idx_map,
        totals,
    )

    # ------------------------------------------------------------------
    # Post‑process: find max revenue and corresponding suppliers
    # ------------------------------------------------------------------
    present = totals != 0.0
    if present.any():
        max_rev = totals[present].max()
        sel_mask = present & (totals == max_rev)
    else:
        max_rev = torch.tensor(0.0, dtype=torch.float64, device=device)
        sel_mask = torch.zeros_like(totals, dtype=torch.bool)

    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # Order by supplier key as required by the SQL spec
    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]
    sel_rev = totals[sel_idx]

    return sel_idx, s_suppkey[sel_idx], sel_rev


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
    Description:
      The date filter, revenue projection, and per‑supplier aggregation are
      performed inside a single Triton kernel (`_q15_kernel`).  This removes
      several intermediate cuDF scans and temporary tensors, cutting the
      HBM traffic roughly by half.  After the kernel finishes we use lightweight
      Torch operations to locate the maximum revenue and retrieve the matching
      supplier rows.
    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    # Convert date bounds to integer days since epoch for fast comparison
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Materialize required columns as Torch tensors
    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    # Execute the fused query core
    sel_idx_t, sel_keys_t, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # Gather the full supplier rows using cuDF indexing
    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
