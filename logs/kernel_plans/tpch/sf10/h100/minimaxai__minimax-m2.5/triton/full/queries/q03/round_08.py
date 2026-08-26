import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# Write the kernel source to a temp file and import it
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _filter_project_kernel(
    l_orderkey_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    l_shipdate_ptr,
    o_orderdate_ptr,
    o_shippriority_ptr,
    out_l_orderkey_ptr,
    out_o_orderdate_ptr,
    out_o_shippriority_ptr,
    out_revenue_ptr,
    counter_ptr,
    n_rows,
    shipdate_lo_days,
    orderdate_hi_days,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows
    
    # Load date columns
    l_shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=0)
    o_orderdate = tl.load(o_orderdate_ptr + offs, mask=mask, other=0)
    
    # Apply filter predicates
    keep = (l_shipdate > shipdate_lo_days) & (o_orderdate < orderdate_hi_days)
    
    # Load other columns
    l_orderkey = tl.load(l_orderkey_ptr + offs, mask=mask, other=0)
    l_extprice = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    l_disc = tl.load(l_discount_ptr + offs, mask=mask, other=0.0)
    o_shippriority = tl.load(o_shippriority_ptr + offs, mask=mask, other=0)
    
    # Compute revenue
    revenue = l_extprice * (1.0 - l_disc)
    
    # Mask revenue to zero where filter fails
    revenue = revenue * tl.cast(keep, tl.float64)
    
    # Compute output index atomically
    idx = tl.atomic_add(counter_ptr, tl.cast(keep, tl.int32))
    
    # Store filtered rows
    tl.store(out_l_orderkey_ptr + idx, l_orderkey, mask=keep)
    tl.store(out_o_orderdate_ptr + idx, o_orderdate, mask=keep)
    tl.store(out_o_shippriority_ptr + idx, o_shippriority, mask=keep)
    tl.store(out_revenue_ptr + idx, revenue, mask=keep)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q3_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _run_filter_project(l_orderkey, l_extendedprice, l_discount, l_shipdate_days, o_orderdate_days, o_shippriority, shipdate_lo_days, orderdate_hi_days):
    n = l_orderkey.shape[0]
    if n == 0:
        empty = torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
        return empty, empty.to(torch.int32), empty.to(torch.int32), torch.empty(0, dtype=torch.float64, device=l_orderkey.device), 0
    
    # Allocate output buffers (max size = n)
    out_lk = torch.empty(n, dtype=torch.int64, device=l_orderkey.device)
    out_od = torch.empty(n, dtype=torch.int32, device=l_orderkey.device)
    out_sp = torch.empty(n, dtype=torch.int32, device=l_orderkey.device)
    out_rev = torch.empty(n, dtype=torch.float64, device=l_orderkey.device)
    counter = torch.zeros(1, dtype=torch.int32, device=l_orderkey.device)
    
    # Launch kernel with fixed BLOCK_SIZE
    BLOCK_SIZE = 1024
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._filter_project_kernel[grid](
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days, 
        o_orderdate_days, o_shippriority, 
        out_lk, out_od, out_sp, out_rev, counter, 
        n, shipdate_lo_days, orderdate_hi_days, 
        BLOCK_SIZE=BLOCK_SIZE
    )
    
    return out_lk, out_od, out_sp, out_rev, counter.item()

def run_query(tables: dict[str, cudf.DataFrame], mktsegment: str = "BUILDING", orderdate_hi: str = "1995-03-15", shipdate_lo: str = "1995-03-15", top_n: int = 10) -> cudf.DataFrame:
    """
    SQL: TPC-H Q3 Shipping Priority query.
    Description: Joins customer, orders, lineitem; filters by market segment and dates;
                 aggregates revenue per (l_orderkey, o_orderdate, o_shippriority);
                 returns top-N sorted by revenue DESC, o_orderdate ASC.
                 Uses cuDF for joins, fused Triton kernel for filter+project,
                 torch for grouping and sorting.
    Params: tables (dict), mktsegment (str), orderdate_hi (str), shipdate_lo (str), top_n (int).
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    
    # Filter customers by mktsegment and join
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")
    
    # Convert date columns to int32 day counts
    o_orderdate_days = ((col["o_orderdate"].astype("int64") // 86400).astype("int32"))
    l_shipdate_days = ((col["l_shipdate"].astype("int64") // 86400).astype("int32"))
    
    # Convert to tensors
    lk_t = torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64)
    rev_t = torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64)
    l_ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    o_order_t = torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32)
    o_ship_t = torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32)
    
    # Run fused filter + project kernel
    lk_f, od_f, sp_f, rev_f, cnt = _run_filter_project(
        lk_t, rev_t, disc_t, l_ship_t, o_order_t, o_ship_t, 
        shipdate_lo_days, orderdate_hi_days
    )
    
    # Trim to actual filtered count
    lk_f, od_f, sp_f, rev_f = lk_f[:cnt], od_f[:cnt], sp_f[:cnt], rev_f[:cnt]
    
    # Group by composite key and aggregate revenue
    keys = torch.stack([lk_f.to(torch.int64), od_f.to(torch.int64), sp_f.to(torch.int64)], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    rev_sum = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=rev_f.device)
    rev_sum.scatter_add_(0, inverse, rev_f)
    
    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)
    
    # Sort and limit
    k = min(top_n, unique_keys.shape[0])
    idx_sec = torch.argsort(u_od, stable=True)
    rev_s, lk_s, od_s, sp_s = rev_sum[idx_sec], u_lk[idx_sec], u_od[idx_sec], u_sp[idx_sec]
    idx_pri = torch.argsort(rev_s, descending=True, stable=True)
    lk_sorted, rev_sorted, od_sorted, sp_sorted = lk_s[idx_pri][:k], rev_s[idx_pri][:k], od_s[idx_pri][:k], sp_s[idx_pri][:k]
    
    # Convert orderdate back to datetime
    od_series = cudf.Series(od_sorted.to(torch.int64) * 86400).astype("datetime64[s]")
    return cudf.DataFrame({
        "l_orderkey": lk_sorted, 
        "revenue": rev_sorted, 
        "o_orderdate": od_series, 
        "o_shippriority": sp_sorted
    })
