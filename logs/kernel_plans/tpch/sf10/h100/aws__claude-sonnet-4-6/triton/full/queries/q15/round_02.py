import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w  in [4, 8]
        for s  in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q15_kernel(
    suppkey_ptr,
    price_ptr,
    discount_ptr,
    shipdate_ptr,
    date_lo,
    date_hi,
    out_ptr,
    suppkey_map_ptr,
    map_size,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    suppkey  = tl.load(suppkey_ptr  + offs, mask=keep, other=0)
    price    = tl.load(price_ptr    + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)

    revenue = price * (1.0 - discount)

    in_map = keep & (suppkey >= 0) & (suppkey < map_size)
    rank   = tl.load(suppkey_map_ptr + suppkey, mask=in_map, other=-1)
    valid  = in_map & (rank >= 0)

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


_K = _load_kernels()

# Cache warm: precompile by running a tiny dummy launch at import time
def _warmup():
    try:
        dev = torch.device("cuda", 0)
        n = 1
        _suppkey  = torch.zeros(n, dtype=torch.int64, device=dev)
        _price    = torch.zeros(n, dtype=torch.float64, device=dev)
        _discount = torch.zeros(n, dtype=torch.float64, device=dev)
        _shipdate = torch.zeros(n, dtype=torch.int32, device=dev)
        _map      = torch.full((2,), -1, dtype=torch.int64, device=dev)
        _out      = torch.zeros(1, dtype=torch.float64, device=dev)
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._q15_kernel[grid](
            _suppkey, _price, _discount, _shipdate,
            0, 1, _out, _map, 2, n,
        )
        torch.cuda.synchronize()
    except Exception:
        pass

_warmup()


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
      TPC-H Q15. Hot path: one fused Triton kernel scans ~60M lineitem rows
      (filter by shipdate, project revenue, scatter-add into per-supplier
      accumulators via direct-address map). cuDF used only for string
      column extraction on the tiny result set.

    Params:
      tables      : dict with "lineitem" and "supplier" cuDF DataFrames.
      shipdate_lo : inclusive lower-bound date (default "1996-01-01").
      shipdate_hi : exclusive upper-bound date (default "1996-04-01").
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Build direct-address suppkey->rank map (100k suppliers, tiny)
    s_suppkey_t = torch.as_tensor(
        df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64
    )
    n_sup = int(s_suppkey_t.numel())
    max_suppkey = int(s_suppkey_t.max().item())
    map_size    = max_suppkey + 1

    suppkey_map = torch.full((map_size,), -1, dtype=torch.int64,
                              device=s_suppkey_t.device)
    ranks = torch.arange(n_sup, dtype=torch.int64, device=s_suppkey_t.device)
    suppkey_map[s_suppkey_t] = ranks

    # Lineitem tensors
    l_suppkey_t = torch.as_tensor(
        df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64
    )
    l_price_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_disc_t = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(), dtype=torch.float64
    )
    l_shipdate_days_t = torch.as_tensor(
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    )

    n   = int(l_suppkey_t.numel())
    out = torch.zeros(n_sup, dtype=torch.float64, device=s_suppkey_t.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q15_kernel[grid](
        l_suppkey_t, l_price_t, l_disc_t, l_shipdate_days_t,
        shipdate_lo_days, shipdate_hi_days,
        out, suppkey_map, map_size, n,
    )

    # Find max-revenue suppliers
    present  = out > 0.0
    max_rev  = out[present].max()
    sel_mask = present & (out == max_rev)
    sel_idx_t = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # Sort by s_suppkey
    sel_keys = s_suppkey_t[sel_idx_t]
    order    = torch.argsort(sel_keys)
    sel_idx_t = sel_idx_t[order]

    sel_rev_t = out[sel_idx_t]

    # Gather string columns from cuDF (tiny result set)
    sel_idx_cpu    = sel_idx_t.cpu().numpy()
    sel_idx_series = cudf.Series(sel_idx_cpu)
    supplier_sel   = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey":     supplier_sel["s_suppkey"],
        "s_name":        supplier_sel["s_name"],
        "s_address":     supplier_sel["s_address"],
        "s_phone":       supplier_sel["s_phone"],
        "total_revenue": cudf.Series(sel_rev_t),
    })
