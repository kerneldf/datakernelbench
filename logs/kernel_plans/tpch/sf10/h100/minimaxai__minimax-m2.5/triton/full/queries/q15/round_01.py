import os
import tempfile
import importlib.util
import linecache

import torch
import triton
import cudf
import pandas as pd

# ----------------------------------------------------------------------
# Triton kernel source – written to disk at import time.
# ----------------------------------------------------------------------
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
def _q15_kernel(
    price_ptr, discount_ptr, suppkey_ptr, shipdate_ptr,
    mapping_ptr, mapping_size,
    date_lo, date_hi,
    out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused filter → project → per‑supplier aggregate for TPC‑H Q15."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # load shipdate (int32 days)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=0)

    # date filter: inclusive lower bound, exclusive upper bound
    keep = (shipdate >= date_lo) & (shipdate < date_hi)

    # load fields only for rows that survive the filter
    suppkey = tl.load(suppkey_ptr + offs, mask=keep, other=0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)

    # revenue = price * (1 - discount)
    revenue = tl.where(keep, price * (1.0 - discount), 0.0)

    # map supplier key → index in the per‑supplier accumulator array
    in_range = suppkey < mapping_size
    idx = tl.where(
        in_range,
        tl.load(mapping_ptr + suppkey, mask=in_range, other=-1),
        -1,
    )

    # only accumulate for valid indices (i.e., supplier exists) and keep
    valid_idx = (idx >= 0) & keep

    # use a harmless offset (0) and zero value for invalid lanes to keep the kernel simple
    ptr_offset = tl.where(valid_idx, idx, 0)
    add_val = tl.where(valid_idx, revenue, 0.0)

    tl.atomic_add(out_ptr + ptr_offset, add_val)
'''

def _load_kernels():
    """Write the kernel source to a temporary file and load it as a module."""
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


def _launch_q15_kernel(
    price: torch.Tensor,
    discount: torch.Tensor,
    suppkey: torch.Tensor,
    shipdate: torch.Tensor,
    mapping: torch.Tensor,
    date_lo: int,
    date_hi: int,
    out: torch.Tensor,
):
    """Launch the fused Triton kernel."""
    n = price.shape[0]
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q15_kernel[grid](
        price,
        discount,
        suppkey,
        shipdate,
        mapping,
        mapping.shape[0],
        date_lo,
        date_hi,
        out,
        n,
    )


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
      TPC‑H Q15 – find the supplier(s) with the highest revenue in a given quarter.
      This implementation fuses the filter, projection and aggregation into a single
      Triton kernel, avoiding multiple passes over the lineitem table and eliminating
      the sort/searchsorted overhead of the reference plan.

    Params:
      tables: dict containing 'lineitem' and 'supplier' cuDF DataFrames.
      shipdate_lo: inclusive lower bound of ship date (YYYY‑MM‑DD).
      shipdate_hi: exclusive upper bound of ship date (YYYY‑MM‑DD).
    """
    # ------------------------------------------------------------------
    # 1. Prepare date bounds (int32 epoch days).
    # ------------------------------------------------------------------
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # ------------------------------------------------------------------
    # 2. Load lineitem columns as GPU tensors.
    # ------------------------------------------------------------------
    df_lineitem = tables["lineitem"]
    l_suppkey_t = torch.as_tensor(
        df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64
    )
    l_price_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_disc_t = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(), dtype=torch.float64
    )
    # Convert datetime64[s] to int32 days (exact same conversion as reference)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )

    # ------------------------------------------------------------------
    # 3. Build supplier‑key → index mapping (O(1) lookup in kernel).
    # ------------------------------------------------------------------
    df_supplier = tables["supplier"]
    s_suppkey_t = torch.as_tensor(
        df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64
    )
    num_suppliers = s_suppkey_t.shape[0]
    max_suppkey = int(s_suppkey_t.max().item())
    # mapping[suppkey] = index in the supplier table (or -1 if not present)
    mapping = torch.full(
        (max_suppkey + 1,), -1, dtype=torch.int32, device=l_suppkey_t.device
    )
    mapping.scatter_(
        0,
        s_suppkey_t.long(),
        torch.arange(num_suppliers, dtype=torch.int32, device=l_suppkey_t.device),
    )

    # ------------------------------------------------------------------
    # 4. Allocate per‑supplier revenue accumulator and launch kernel.
    # ------------------------------------------------------------------
    totals = torch.zeros(num_suppliers, dtype=torch.float64, device=l_suppkey_t.device)

    _launch_q15_kernel(
        l_price_t,
        l_disc_t,
        l_suppkey_t,
        l_shipdate_days_t,
        mapping,
        shipdate_lo_days,
        shipdate_hi_days,
        totals,
    )

    # ------------------------------------------------------------------
    # 5. Find suppliers with the maximum revenue.
    # ------------------------------------------------------------------
    max_rev = totals.max()
    sel_mask = totals == max_rev
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # Order selected suppliers by s_suppkey (ascending)
    if sel_idx.numel() > 0:
        sel_suppkey = s_suppkey_t[sel_idx]
        order = torch.argsort(sel_suppkey)
        sel_idx = sel_idx[order]

    # ------------------------------------------------------------------
    # 6. Gather string columns from the supplier table and build result.
    # ------------------------------------------------------------------
    sel_idx_series = cudf.Series(sel_idx)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    result = cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(totals[sel_idx].cpu()),
    })
    return result
