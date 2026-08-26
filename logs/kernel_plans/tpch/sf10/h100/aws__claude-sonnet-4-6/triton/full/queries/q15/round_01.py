import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source — written to disk so @triton.jit works under exec/load
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w  in [4, 8]
        for s  in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q15_filter_revenue_kernel(
    suppkey_ptr,        # int64 lineitem suppkey
    price_ptr,          # float64 extendedprice
    discount_ptr,       # float64 discount
    shipdate_ptr,       # int32  epoch-days
    date_lo,            # int32  scalar
    date_hi,            # int32  scalar
    out_ptr,            # float64[n_sup]  scatter-add target (indexed by dense rank)
    suppkey_map_ptr,    # int64[max_suppkey+1]  suppkey -> dense rank (-1 if absent)
    map_size,           # int64  length of suppkey_map
    n_elements,         # int64
    BLOCK_SIZE: tl.constexpr,
):
    """
    One fused pass over lineitem:
      1. load shipdate (int32) -> filter by [date_lo, date_hi)
      2. conditionally load suppkey, price, discount for survivors
      3. compute revenue = price * (1 - discount)
      4. map suppkey -> dense rank via direct-address table
      5. tl.atomic_add into per-supplier accumulator
    """
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load shipdate first (cheapest filter, int32)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    # Conditional loads for expensive columns
    suppkey  = tl.load(suppkey_ptr  + offs, mask=keep, other=0)
    price    = tl.load(price_ptr    + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)

    revenue = price * (1.0 - discount)

    # Map suppkey -> dense rank; guard OOB
    in_map = keep & (suppkey >= 0) & (suppkey < map_size)
    rank = tl.load(suppkey_map_ptr + suppkey, mask=in_map, other=-1)
    valid = in_map & (rank >= 0)

    # Scatter revenue into output accumulators
    tl.atomic_add(out_ptr + rank, tl.where(valid, revenue, 0.0))
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path   = os.path.join(tmpdir, "_q15_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q15_kernels", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()  # compile at import time


# ---------------------------------------------------------------------------
# Host-side launcher
# ---------------------------------------------------------------------------

def _launch_filter_revenue(
    l_suppkey:      torch.Tensor,   # int64
    l_price:        torch.Tensor,   # float64
    l_discount:     torch.Tensor,   # float64
    l_shipdate_days: torch.Tensor,  # int32
    suppkey_map:    torch.Tensor,   # int64, size = max_suppkey+1
    n_sup:          int,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Runs the fused Triton kernel: filter -> project -> scatter-add.
    Returns float64 tensor of shape [n_sup] with per-supplier revenue.
    Runs entirely on GPU in one HBM pass over lineitem columns.
    """
    n   = l_suppkey.numel()
    out = torch.zeros(n_sup, dtype=torch.float64, device=l_suppkey.device)
    map_size = suppkey_map.numel()

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q15_filter_revenue_kernel[grid](
        l_suppkey, l_price, l_discount, l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days,
        out, suppkey_map, map_size, n,
    )
    return out


# ---------------------------------------------------------------------------
# run_query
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
        WHERE l_shipdate >= DATE '1996-01-01'
          AND l_shipdate < DATE '1996-04-01'
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;

    Description:
      TPC-H Q15 — find the supplier(s) with the highest total revenue in a given quarter.

      Hot-path split:
        * **cuDF**: column extraction, dtype conversion (cheap, < 1% of wall time).
        * **Triton (fused GPU kernel)**: single HBM pass over ~60 M lineitem rows;
          fuses shipdate filter, revenue projection (price*(1-disc)), and scatter-add
          into per-supplier accumulators — avoids materialising intermediate filtered
          columns, reducing HBM traffic from ~5 passes to 1.
        * **PyTorch (device tensors)**: max-reduction and boolean mask to find top
          supplier(s); sort by suppkey.
        * **cuDF**: string/phone columns gathered from supplier table by index.

      Why faster: the reference plan performs filter, project, sort, searchsorted,
      scatter, unsort as separate eager passes.  The fused Triton kernel does it in
      one read sweep using a direct-address lookup table (suppkey → dense rank) built
      from the supplier table (100 k rows ≪ L2).

    Params:
      tables       (dict): must contain "lineitem" and "supplier" cuDF DataFrames.
      shipdate_lo  (str): inclusive lower-bound date string (default "1996-01-01").
      shipdate_hi  (str): exclusive upper-bound date string (default "1996-04-01").
    """
    df_lineitem  = tables["lineitem"]
    df_supplier  = tables["supplier"]

    # ---- date bounds as int32 epoch days --------------------------------
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # ---- supplier table: build dense rank mapping -----------------------
    # s_suppkey is unique; build a direct-address array suppkey->rank
    # so the kernel can scatter with a single array lookup (no binary search)
    s_suppkey_t = torch.as_tensor(
        df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64
    )
    n_sup = int(s_suppkey_t.numel())

    max_suppkey  = int(s_suppkey_t.max().item())
    map_size     = max_suppkey + 1
    # Fill with -1 (absent), then write rank at each suppkey position
    suppkey_map  = torch.full((map_size,), -1, dtype=torch.int64,
                               device=s_suppkey_t.device)
    ranks        = torch.arange(n_sup, dtype=torch.int64, device=s_suppkey_t.device)
    suppkey_map[s_suppkey_t] = ranks          # O(n_sup) scatter, tiny

    # ---- lineitem tensors -----------------------------------------------
    l_suppkey_t = torch.as_tensor(
        df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64
    )
    l_price_t   = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_disc_t    = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(), dtype=torch.float64
    )
    l_shipdate_days_t = torch.as_tensor(
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    )

    # ---- fused Triton kernel: filter + project + scatter-add -----------
    totals = _launch_filter_revenue(
        l_suppkey_t, l_price_t, l_disc_t, l_shipdate_days_t,
        suppkey_map, n_sup,
        shipdate_lo_days, shipdate_hi_days,
    )   # shape [n_sup], float64

    # ---- find suppliers present (non-zero revenue) and at maximum ------
    # "present" = had at least one qualifying lineitem row
    # We detect this as totals > 0 (revenue is always positive for real rows)
    present   = totals > 0.0
    max_rev   = totals[present].max()
    sel_mask  = present & (totals == max_rev)
    sel_idx_t = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)  # ranks

    # Sort selected suppliers by s_suppkey (ascending)
    sel_keys  = s_suppkey_t[sel_idx_t]
    order     = torch.argsort(sel_keys)
    sel_idx_t = sel_idx_t[order]

    # ---- gather string columns from cuDF supplier table ----------------
    sel_idx_np = sel_idx_t.cpu().numpy()
    sel_idx_series = cudf.Series(sel_idx_np)
    supplier_sel   = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    sel_rev_t = totals[sel_idx_t]   # float64 tensor

    return cudf.DataFrame({
        "s_suppkey":    supplier_sel["s_suppkey"],
        "s_name":       supplier_sel["s_name"],
        "s_address":    supplier_sel["s_address"],
        "s_phone":      supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
