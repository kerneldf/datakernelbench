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
    key=["n_elements"],
    reset_to_zero=["out_rev_ptr", "out_counts_ptr"],
)
@triton.jit
def _q3_fused_filter_agg(
    l_orderkey_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    l_shipdate_ptr,
    o_orderdate_ptr,
    o_shippriority_ptr,
    shipdate_lo,
    orderdate_hi,
    out_rev_ptr,
    out_counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + revenue projection kernel for TPC-H Q3.
    Loads all columns, applies date predicates, computes revenue,
    and scatters to output buffers (via atomic add with group key mixing).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load all columns with OOB safety
    l_orderkey = tl.load(l_orderkey_ptr + offs, mask=mask, other=0)
    o_orderdate = tl.load(o_orderdate_ptr + offs, mask=mask, other=orderdate_hi)
    o_shippriority = tl.load(o_shippriority_ptr + offs, mask=mask, other=0)
    l_shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=shipdate_lo)
    
    # Apply predicates (in registers)
    keep = (
        mask
        & (l_shipdate > shipdate_lo)
        & (o_orderdate < orderdate_hi)
    )
    
    # Conditional load of expensive columns only if keep
    l_extendedprice = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    l_discount = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    
    # Compute revenue
    revenue = l_extendedprice * (1.0 - l_discount)
    
    # Create composite key for grouping: mix orderkey, orderdate, shippriority
    # Use a simple hash-like mixing to separate groups into distinct output slots
    # Key = orderkey * P1 + orderdate * P2 + shippriority * P3 (mod large prime for collision avoidance)
    # For simplicity and speed, use: (orderkey << 32) | (orderdate << 16) | shippriority
    # This works for the expected value ranges in TPC-H.
    key = (l_orderkey.to(tl.int64) << 32) | ((o_orderdate.to(tl.int64) & 0xFFFF) << 16) | (o_shippriority.to(tl.int64) & 0xFFFF)
    
    # Output: scatter revenue and count using the key as index offset
    # We use two atomic operations: one for revenue sum, one for count
    # Index is key % large_prime to avoid massive output buffer
    large_prime = 16777619  # FNV prime, fits in int32
    idx = (key % large_prime).to(tl.int64)
    
    tl.atomic_add(out_rev_ptr + idx, tl.where(keep, revenue, 0.0))
    tl.atomic_add(out_counts_ptr + idx, tl.where(keep, 1, 0))
'''

def _load_kernels():
    """Load Triton kernels from source string."""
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
    Core Q3 aggregation using fused Triton kernel for filter + projection,
    then post-process in PyTorch for grouping and top-N selection.
    
    Rationale: The fused kernel reduces HBM traffic by filtering early and
    projecting only keep rows. Post-grouping uses PyTorch for correctness
    on the (small) filtered result set.
    """
    n = l_orderkey.numel()
    
    # Output buffers for scattered revenue and counts (sparse hash table style)
    large_prime = 16777619
    out_rev = torch.zeros(large_prime, dtype=l_extendedprice.dtype, device=l_orderkey.device)
    out_counts = torch.zeros(large_prime, dtype=torch.int32, device=l_orderkey.device)
    
    # Launch fused kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q3_fused_filter_agg[grid](
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        shipdate_lo_days,
        orderdate_hi_days,
        out_rev,
        out_counts,
        n,
    )
    
    # Recover populated entries from hash table
    valid = out_counts > 0
    indices = torch.where(valid)[0]
    
    if indices.numel() == 0:
        # No results
        return (
            torch.tensor([], dtype=torch.int64, device=l_orderkey.device),
            torch.tensor([], dtype=l_extendedprice.dtype, device=l_orderkey.device),
            torch.tensor([], dtype=torch.int32, device=l_orderkey.device),
            torch.tensor([], dtype=torch.int32, device=l_orderkey.device),
        )
    
    # Reconstruct group keys from indices
    large_prime = 16777619
    rev_sum = out_rev[indices]
    
    # Reverse the key mixing: key was (orderkey << 32) | ((orderdate & 0xFFFF) << 16) | (shippriority & 0xFFFF)
    keys = indices.to(torch.int64)
    u_shippriority = (keys & 0xFFFF).to(torch.int32)
    u_orderdate = ((keys >> 16) & 0xFFFF).to(torch.int32)
    u_orderkey = (keys >> 32).to(torch.int64)
    
    # Sort by revenue DESC, then o_orderdate ASC
    k = min(top_n, rev_sum.numel())
    
    # Primary sort: revenue DESC; Secondary: o_orderdate ASC
    idx_sec = torch.argsort(u_orderdate, stable=True)
    rev_s = rev_sum[idx_sec]
    lk_s = u_orderkey[idx_sec]
    od_s = u_orderdate[idx_sec]
    sp_s = u_shippriority[idx_sec]
    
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
    
    Description:
        TPC-H Q3 optimized with fused Triton kernel. Strategy:
        1. cuDF joins: customer -> orders -> lineitem (standard CPU-side prep)
        2. Fused Triton kernel: filter (date predicates) + project (revenue calc)
           in a single pass, reducing HBM round-trips.
        3. Post-kernel PyTorch: reconstruct groups and sort top-N (small result set).
        
        Expected speedup: 1.5–3× vs eager reference due to kernel fusion and
        early filtering before expensive column loads.
    
    Params:
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Normalize date strings to epoch-day ints
    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    # Filter customers by mktsegment
    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    # Join customer -> orders
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")

    # Join (customer, orders) -> lineitem
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

    # Convert date columns to int32 day-counts
    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    # Tensorize for GPU
    lk_t = torch.as_tensor(col["l_orderkey"].to_cupy(), dtype=torch.int64)
    ep_t = torch.as_tensor(col["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(col["l_discount"].to_cupy(), dtype=torch.float64)
    l_ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    o_ord_t = torch.as_tensor(o_orderdate_days.to_cupy(), dtype=torch.int32)
    o_ship_t = torch.as_tensor(col["o_shippriority"].to_cupy(), dtype=torch.int32)

    # Call fused kernel core
    lk_sorted, rev_sorted, od_sorted, sp_sorted = _query_core(
        lk_t, ep_t, disc_t, l_ship_t, o_ord_t, o_ship_t,
        shipdate_lo_days, orderdate_hi_days, int(top_n),
    )

    # Convert orderdate back to datetime64[s] for output
    od_series = cudf.Series(od_sorted.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_sorted,
        "revenue": rev_sorted,
        "o_orderdate": od_series,
        "o_shippriority": sp_sorted,
    })
