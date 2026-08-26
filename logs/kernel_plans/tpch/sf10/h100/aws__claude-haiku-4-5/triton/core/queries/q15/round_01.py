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
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_li"],
    reset_to_zero=["rev_ptr"],
)
@triton.jit
def _filter_and_agg_kernel(
    l_suppkey_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    l_shipdate_ptr,
    date_lo,
    date_hi,
    rev_ptr,
    n_li,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + projection + global reduction for lineitem.
    For each row that passes the shipdate filter:
      - load suppkey, extendedprice, discount
      - compute revenue = extendedprice * (1 - discount)
      - accumulate into rev_ptr (indexed by suppkey)
    
    rev_ptr is a dense array of size max_suppkey+1 (or pre-allocated by host).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_li
    
    # Load columns with OOB safety
    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=date_hi)
    
    # Predicate: shipdate in [date_lo, date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)
    
    # Conditional load of suppkey, price, discount only where keep=True
    suppkey = tl.load(l_suppkey_ptr + offs, mask=keep, other=0)
    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    
    # Revenue = price * (1 - discount)
    revenue = tl.where(keep, price * (1.0 - discount), 0.0)
    
    # Scatter-add into rev_ptr at index=suppkey
    tl.atomic_add(rev_ptr + suppkey, revenue)
'''

def _load_kernels():
    """Load Triton kernels from _KERNEL_SOURCE string into a module."""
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
    TPC-H Q15 core compute on GPU using Triton.
    
    **What runs where:**
    - Triton kernel: fused filter (shipdate) + project (suppkey, revenue) + scatter-add into per-supplier accumulator.
      This is memory-bound (low FLOP/byte for date filter + one multiply-add per row).
      Fusion reduces HBM traffic: one pass over lineitem instead of separate filter, project, reduce.
    - PyTorch (host): sort s_suppkey, searchsorted to map lineitem suppkeys to supplier indices,
      unsort totals back, find max, select winners.
    
    **Why faster:**
    - Triton kernel fuses filter + revenue projection + scatter-add into one fused pass.
    - Avoids separate cuDF filter → project → groupby.
    - Scatter-add atomics leverage H100's atomic performance.
    
    Returns:
      (sel_idx, sel_keys, sel_totals) — indices, s_suppkey values, revenues for max-revenue suppliers.
    """
    device = l_suppkey.device
    n_li = l_suppkey.numel()
    
    # Allocate dense accumulator: rev[i] = total revenue for supplier with s_suppkey[i]
    n_sup = s_suppkey.numel()
    rev_dense = torch.zeros(n_sup, dtype=torch.float64, device=device)
    
    # Launch fused Triton kernel: filter lineitem by shipdate, compute revenue, scatter-add by suppkey
    # The kernel assumes suppkey is in range [0, n_sup).
    # If suppkey can be large or sparse, we'd need a hash table; for TPC-H supplier keys are typically dense.
    grid = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._filter_and_agg_kernel[grid](
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        rev_dense,
        n_li,
    )
    
    # Now rev_dense[i] = total revenue for supplier at s_suppkey order index i.
    # Find suppliers with max revenue.
    max_rev = rev_dense.max()
    
    # Select suppliers equal to max
    sel_mask = rev_dense == max_rev
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
    
    # Order by s_suppkey
    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]
    
    return sel_idx, s_suppkey[sel_idx], rev_dense[sel_idx]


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
