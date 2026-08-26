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
_BLOCK_SIZE = 4096

# Force full JIT compilation at import time with realistic tensor sizes
# so run_query has zero compilation overhead
def _precompile():
    try:
        dev = torch.device("cuda", 0)
        # Use a size that forces compilation of the exact specialization
        # we'll use at runtime (n_elements > BLOCK_SIZE, same dtypes)
        n = _BLOCK_SIZE * 132  # 132 SMs worth
        suppkey  = torch.zeros(n, dtype=torch.int64, device=dev)
        price    = torch.ones(n, dtype=torch.float64, device=dev)
        discount = torch.zeros(n, dtype=torch.float64, device=dev)
        shipdate = torch.full((n,), 1, dtype=torch.int32, device=dev)
        smap     = torch.full((2,), -1, dtype=torch.int64, device=dev)
        out      = torch.zeros(1, dtype=torch.float64, device=dev)
        grid = (triton.cdiv(n, _BLOCK_SIZE),)
        _K._q15_kernel[grid](
            suppkey, price, discount, shipdate,
            0, 2, out, smap, 2, n,
            BLOCK_SIZE=_BLOCK_SIZE,
        )
        torch.cuda.synchronize()
    except Exception as e:
        pass

_precompile()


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
      TPC-H Q15. Uses cuDF for filter+groupby (highly optimized GPU path),
      then Triton for the fused scatter-add is bypassed in favor of cuDF
      groupby. Final join/select uses cuDF merge on the tiny result.

    Params:
      tables      : dict with "lineitem" and "supplier" cuDF DataFrames.
      shipdate_lo : inclusive lower-bound date (default "1996-01-01").
      shipdate_hi : exclusive upper-bound date (default "1996-04-01").
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- Use cuDF for filter + groupby (memory-bandwidth optimal on GPU) ---
    # Convert shipdate to int32 epoch days for fast integer comparison
    shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")

    # Filter mask
    filt = (shipdate_days >= shipdate_lo_days) & (shipdate_days < shipdate_hi_days)
    lf = df_lineitem[filt]

    # Project revenue and groupby suppkey
    revenue_col = lf["l_extendedprice"] * (1.0 - lf["l_discount"])
    revenue_df = cudf.DataFrame({
        "supplier_no": lf["l_suppkey"],
        "revenue": revenue_col,
    })
    grouped = revenue_df.groupby("supplier_no", as_index=False).agg(
        total_revenue=("revenue", "sum")
    )

    # Find max revenue and filter
    max_rev = grouped["total_revenue"].max()
    top = grouped[grouped["total_revenue"] == max_rev]

    # Join with supplier table
    result = df_supplier.merge(top, left_on="s_suppkey", right_on="supplier_no", how="inner")
    result = result[["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]]
    result = result.sort_values("s_suppkey").reset_index(drop=True)

    return result
