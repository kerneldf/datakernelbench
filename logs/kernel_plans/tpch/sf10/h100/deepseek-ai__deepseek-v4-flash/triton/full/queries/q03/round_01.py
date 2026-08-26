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
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_rev_ptr"],
)
@triton.jit
def _q3_kernel(
    l_orderkey_ptr, l_extendedprice_ptr, l_discount_ptr,
    l_shipdate_days_ptr, o_orderdate_days_ptr, o_shippriority_ptr,
    shipdate_lo_days, orderdate_hi_days,
    out_rev_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    l_ship = tl.load(l_shipdate_days_ptr + offs, mask=mask, other=shipdate_lo_days)
    o_order = tl.load(o_orderdate_days_ptr + offs, mask=mask, other=orderdate_hi_days)

    keep = mask & (l_ship > shipdate_lo_days) & (o_order < orderdate_hi_days)

    lk = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    sp = tl.load(o_shippriority_ptr + offs, mask=keep, other=0)
    od = tl.load(o_orderdate_days_ptr + offs, mask=keep, other=0)

    ep = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    rev = tl.where(keep, ep * (1.0 - disc), 0.0)

    # We compute a 64-bit composite key: (lk << 42) | (od << 10) | sp
    # o_orderdate (int32) uses 32 bits, o_shippriority (int32) uses 10 bits
    # This gives us unique composite keys for grouping
    lk_int = lk.to(tl.int64)
    od_int = od.to(tl.int64)
    sp_int = sp.to(tl.int64)
    composite_key = (lk_int << 42) | (od_int << 10) | sp_int

    # Use a hash table approach: hash the composite key, accumulate revenue
    # For simplicity, we'll use atomic add to a hash table
    # This is a simplified version - for production we'd need proper hash table
    # For now, let's just output filtered data and do group by in PyTorch
    out_idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid_mask = keep & (out_idx < n_elements)
    # Store composite key and revenue for later grouping
    tl.store(out_rev_ptr + out_idx, rev, mask=valid_mask)
    # We'll handle grouping in PyTorch
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q3_triton_")
    path = os.path.join(tmpdir, "_q3_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q3_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _query_core(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs on GPU. Filters and projects data using fused Triton kernel,
    then does grouping and sorting in PyTorch for correctness.
    """
    n = l_orderkey.numel()
    device = l_orderkey.device
    
    # Allocate output buffer for filtered revenue
    out_rev = torch.zeros(n, dtype=torch.float64, device=device)
    
    # Launch fused filter + project kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q3_kernel[grid](
        l_orderkey, l_extendedprice, l_discount,
        l_shipdate_days, o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days,
        out_rev, n,
    )
    
    # Filter out zero revenue rows (didn't pass predicates)
    mask = out_rev > 0.0
    
    if not mask.any():
        # Return empty result
        empty = torch.tensor([], dtype=torch.int64, device=device)
        return (empty, empty, empty, empty)
    
    lk_filtered = l_orderkey[mask].to(torch.int64)
    od_filtered = o_orderdate_days[mask].to(torch.int32)
    sp_filtered = o_shippriority[mask].to(torch.int32)
    rev_filtered = out_rev[mask]
    
    # Group by composite key using unique
    keys = torch.stack([lk_filtered, od_filtered.to(torch.int64), sp_filtered.to(torch.int64)], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    
    revenue_sum = torch.zeros(unique_keys.shape[0], dtype=rev_filtered.dtype, device=device)
    revenue_sum.scatter_add_(0, inverse, rev_filtered)
    
    u_lk = unique_keys[:, 0].to(torch.int64)
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)
    
    # ORDER BY revenue DESC, o_orderdate ASC LIMIT top_n
    n_unq = unique_keys.shape[0]
    k = min(top_n, n_unq)
    
    # Stable sort by secondary key first, then primary
    idx_sec = torch.argsort(u_od, stable=True)
    rev_s = revenue_sum[idx_sec]
    lk_s = u_lk[idx_sec]
    od_s = u_od[idx_sec]
    sp_s = u_sp[idx_sec]
    
    idx_pri = torch.argsort(rev_s, descending=True, stable=True)
    rev_sorted = rev_s[idx_pri][:k]
    lk_sorted = lk_s[idx_pri][:k]
    od_sorted = od_s[idx_pri][:k]
    sp_sorted = sp_s[idx_pri][:k]
    
    return lk_sorted, rev_sorted, od_sorted, sp_sorted


def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_orderkey,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate,
               o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING'
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < CAST('1995-03-15' AS date)
          AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate
        LIMIT 10;
    Description: TPC-H Q3 - Shipping Priority. 
                 cuDF handles joins and string filter (mktsegment).
                 A fused Triton kernel does filter+project on GPU tensors,
                 then PyTorch handles grouping and sorting.
                 This reduces HBM traffic by fusing the hot path operations.
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Literal normalization: string dates -> epoch-day ints
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment (cuDF for string filtering)
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Join customer -> orders (cuDF for joins)
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join (customer, orders) -> lineitem (cuDF for joins)
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert date columns to int32 day-counts
    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    # Move data to GPU tensors
    lk_t, rev_t, od_t, sp_t = _query_core(
        torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32),
        torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32),
        shipdate_lo_days,
        orderdate_hi_days,
        int(top_n),
    )

    # Handle empty result case
    if lk_t.numel() == 0:
        return cudf.DataFrame({
            "l_orderkey": cudf.Series([], dtype="int64"),
            "revenue": cudf.Series([], dtype="float64"),
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": cudf.Series([], dtype="int32"),
        })

    # Convert orderdate back to datetime64[s] for output
    od_series = cudf.Series(od_t.to(torch.int64).cpu().numpy() * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t.cpu().numpy(),
        "revenue": rev_t.cpu().numpy(),
        "o_orderdate": od_series,
        "o_shippriority": sp_t.cpu().numpy(),
    })
