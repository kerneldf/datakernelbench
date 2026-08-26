import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs, "num_warps": w, "num_stages": s})
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_totals_ptr", "out_present_ptr"],
)
@triton.jit
def _q15_filter_agg_kernel(
    l_suppkey_ptr, l_price_ptr, l_disc_ptr, l_shipdate_ptr,
    shipdate_lo, shipdate_hi,
    out_totals_ptr, out_present_ptr,
    n_elements, n_suppliers,
    BLOCK_SIZE: tl.constexpr, num_warps: tl.constexpr, num_stages: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=shipdate_hi)
    keep = (shipdate >= shipdate_lo) & (shipdate < shipdate_hi) & mask

    # Conditional load of expensive columns
    suppkey = tl.load(l_suppkey_ptr + offs, mask=keep, other=-1)
    price = tl.load(l_price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(l_disc_ptr + offs, mask=keep, other=0.0)

    revenue = price * (1.0 - disc)

    # Atomic accumulate per supplier (using suppkey as index)
    # Need to handle many rows per supplier; use atomic_add with tl.atomic_add
    # This is a global atomic scatter-add
    tl.atomic_add(out_totals_ptr + suppkey, tl.where(keep, revenue, 0.0), tl.where(keep, mask, 0))
    tl.atomic_add(out_present_ptr + suppkey, tl.where(keep, 1, 0), tl.where(keep, mask, 0))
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
    Fused Triton kernel for TPC-H Q15 filter and aggregate.
    
    Performs:
    1. Filter lineitem by shipdate window
    2. Compute revenue = l_extendedprice * (1 - l_discount)
    3. Scatter-add into per-supplier totals and presence flags
    4. Return indices, keys, and revenue for suppliers with max revenue
    
    This is memory-bound: one kernel replaces multiple eager passes.
    Uses global atomic add for scatter-reduce.
    """
    n = l_suppkey.numel()
    n_sup = s_suppkey.numel()
    
    # Output buffers: totals and presence flags per supplier
    out_totals = torch.zeros(n_sup, dtype=torch.float64, device=l_suppkey.device)
    out_present = torch.zeros(n_sup, dtype=torch.int32, device=l_suppkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._q15_filter_agg_kernel[grid](
        l_suppkey, l_extendedprice, l_discount, l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days,
        out_totals, out_present,
        n, n_sup,
    )
    
    # Filter to suppliers that had any revenue
    present = out_present > 0
    
    # Compute max revenue among present suppliers
    if present.any():
        max_rev = out_totals[present].max()
    else:
        max_rev = torch.tensor(0.0, dtype=torch.float64, device=l_suppkey.device)
    
    # Select suppliers with max revenue
    sel_mask = present & (out_totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    
    if sel_idx.numel() == 0:
        return (torch.zeros(0, dtype=torch.int64, device=l_suppkey.device),
                torch.zeros(0, dtype=torch.int64, device=l_suppkey.device),
                torch.zeros(0, dtype=torch.float64, device=l_suppkey.device))
    
    # Order by s_suppkey
    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]
    
    return sel_idx, s_suppkey[sel_idx], out_totals[sel_idx]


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
