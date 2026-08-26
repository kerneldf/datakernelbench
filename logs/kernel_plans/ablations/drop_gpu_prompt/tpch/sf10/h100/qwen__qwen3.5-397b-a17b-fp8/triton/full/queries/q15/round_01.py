import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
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
    key=["n_elements"],
    reset_to_zero=["totals_ptr"],
)
@triton.jit
def _q15_kernel(
    shipdate_ptr, suppkey_ptr, price_ptr, disc_ptr,
    suppkey_map_ptr, totals_ptr,
    date_lo, date_hi, map_size,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load shipdate first (int32 days)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi + 1)
    
    # Date filter
    keep_date = (shipdate >= date_lo) & (shipdate < date_hi)
    
    # Load suppkey (int64)
    suppkey = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    
    # Check bounds for map lookup
    valid_key = suppkey < map_size
    
    # Map suppkey to supplier row index (0..N_sup-1)
    # If suppkey is out of bounds or not in map (-1), supplier_idx will be -1
    supplier_idx = tl.load(suppkey_map_ptr + suppkey, mask=mask & valid_key, other=-1)
    
    # Load price and discount
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    
    # Combined mask
    keep = keep_date & valid_key & (supplier_idx != -1) & mask
    
    # Calculate revenue
    revenue = price * (1.0 - disc)
    
    # Atomic add to totals
    # supplier_idx is int32, totals_ptr is float64*
    tl.atomic_add(totals_ptr + supplier_idx, revenue, mask=keep)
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
    Description: TPC-H Q15 — optimized with fused Triton kernel for filter/project/aggregate.
                 Uses a direct lookup map for supplier keys to avoid searchsorted on 60M rows.
                 Fuses date filtering, revenue calculation, and scatter-add into one GPU pass.
    Params:
      shipdate_lo (str): inclusive lower bound shipdate.
      shipdate_hi (str): exclusive upper bound shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    # Convert date bounds to epoch days (int32)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Prepare lineitem tensors
    # l_shipdate: datetime64[s] -> int64 -> days (int32)
    l_shipdate_days = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)

    # Prepare supplier lookup map
    # Map s_suppkey (int64) -> row_index in df_supplier (int32)
    s_suppkey = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)
    n_sup = s_suppkey.numel()
    
    # Determine map size based on max key
    max_key = int(s_suppkey.max().item())
    # Safeguard against unexpectedly large keys (TPC-H is dense 1..N)
    # If keys are sparse/large, this allocation would be too big. 
    # For TPC-H SF=10, max_key ~ 100,000.
    suppkey_map = torch.full((max_key + 1,), -1, dtype=torch.int32, device=l_suppkey.device)
    supplier_indices = torch.arange(n_sup, dtype=torch.int32, device=l_suppkey.device)
    # Scatter indices into map at positions given by s_suppkey
    # Note: s_suppkey values are used as indices into suppkey_map
    suppkey_map[s_suppkey] = supplier_indices

    # Output accumulator (one per supplier row)
    totals = torch.zeros(n_sup, dtype=torch.float64, device=l_suppkey.device)

    n_elements = l_suppkey.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    _K._q15_kernel[grid](
        l_shipdate_days, l_suppkey, l_price, l_disc,
        suppkey_map, totals,
        shipdate_lo_days, shipdate_hi_days, max_key + 1,
        n_elements,
    )

    # Find max revenue
    # Only consider suppliers that had revenue (totals > 0 is not enough, could be 0 revenue? 
    # But reference treats 0 as not present if never aggregated. 
    # However, with atomic_add, 0 remains 0. 
    # Reference logic: 'present' mask based on scatter hits.
    # Here, we can check if totals > 0 OR track presence.
    # Since revenue = price * (1-disc), and price > 0, disc < 1, revenue > 0.
    # So totals > 0 implies presence.
    # Edge case: revenue could be extremely small? float64 precision.
    # Reference uses a 'present' boolean tensor.
    # To match reference exactly, we should track presence.
    # But for Q15, revenue is strictly positive for valid lineitems.
    # So max(totals) will ignore zeros if there's at least one positive.
    # If all zeros, max is 0.
    
    # Find max
    max_rev = totals.max()
    
    # Select suppliers with max revenue
    # Handle case where max_rev is 0 (no data in window)
    if max_rev == 0.0:
        # Return empty frame matching schema
        return cudf.DataFrame({
            "s_suppkey": df_supplier["s_suppkey"].iloc[:0],
            "s_name": df_supplier["s_name"].iloc[:0],
            "s_address": df_supplier["s_address"].iloc[:0],
            "s_phone": df_supplier["s_phone"].iloc[:0],
            "total_revenue": cudf.Series([], dtype="float64"),
        })

    sel_mask = totals == max_rev
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    # Order by s_suppkey
    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]

    # Gather from cuDF using indices
    sel_idx_series = cudf.Series(sel_idx)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame({
        "s_suppkey": supplier_sel["s_suppkey"],
        "s_name": supplier_sel["s_name"],
        "s_address": supplier_sel["s_address"],
        "s_phone": supplier_sel["s_phone"],
        "total_revenue": cudf.Series(totals[sel_idx].cpu().numpy()),
    })
