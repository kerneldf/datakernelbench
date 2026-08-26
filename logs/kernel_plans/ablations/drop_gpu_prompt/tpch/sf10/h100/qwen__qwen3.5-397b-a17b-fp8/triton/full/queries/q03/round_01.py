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
    reset_to_zero=["revenue_ptr", "valid_mask_ptr"],
)
@triton.jit
def _q3_filter_revenue_kernel(
    l_orderkey_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    l_shipdate_ptr,
    o_orderdate_ptr,
    o_shippriority_ptr,
    shipdate_lo_days,
    orderdate_hi_days,
    revenue_ptr,
    valid_mask_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q3: filter by date predicates + compute revenue.
    Memory-bound optimization: one pass over all columns instead of multiple.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load all columns with safe defaults for OOB
    l_orderkey = tl.load(l_orderkey_ptr + offs, mask=mask, other=0)
    l_extendedprice = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    l_discount = tl.load(l_discount_ptr + offs, mask=mask, other=0.0)
    l_shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=orderdate_hi_days)
    o_orderdate = tl.load(o_orderdate_ptr + offs, mask=mask, other=shipdate_lo_days)
    o_shippriority = tl.load(o_shippriority_ptr + offs, mask=mask, other=0)
    
    # Apply date filters: l_shipdate > shipdate_lo AND o_orderdate < orderdate_hi
    date_filter = (l_shipdate > shipdate_lo_days) & (o_orderdate < orderdate_hi_days)
    keep = mask & date_filter
    
    # Compute revenue = l_extendedprice * (1 - l_discount)
    revenue = l_extendedprice * (1.0 - l_discount)
    
    # Store revenue and validity mask
    tl.store(revenue_ptr + offs, revenue, mask=mask)
    tl.store(valid_mask_ptr + offs, keep.to(tl.int32), mask=mask)
'''


def _load_kernels():
    """
    Load Triton kernels from a temporary on-disk file.
    Required because @triton.jit functions must be defined in a real Python file.
    """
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


def _launch_q3_filter(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Launch Triton kernel for fused filter + revenue calculation.
    Returns: (revenue tensor, valid_mask tensor) for all input rows.
    """
    n = l_orderkey.numel()
    revenue = torch.zeros(n, dtype=torch.float64, device=l_orderkey.device)
    valid_mask = torch.zeros(n, dtype=torch.int32, device=l_orderkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q3_filter_revenue_kernel[grid](
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        shipdate_lo_days,
        orderdate_hi_days,
        revenue,
        valid_mask,
        n,
    )
    return revenue, valid_mask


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
    Core query logic using Triton for fused filter+revenue, PyTorch for groupby+sort.
    
    GPU execution:
    - Triton kernel: filter rows by date predicates + compute revenue (fused, memory-bound)
    - PyTorch: apply mask, groupby via unique+scatter_add, sort, limit
    
    Why faster: Single Triton pass reduces HBM traffic vs separate filter/project operations.
    """
    # Use Triton kernel for fused filter + revenue calculation
    revenue, valid_mask = _launch_q3_filter(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        shipdate_lo_days,
        orderdate_hi_days,
    )
    
    # Apply mask to get filtered rows
    mask = valid_mask.to(torch.bool)
    lk = l_orderkey[mask]
    od = o_orderdate_days[mask]
    sp = o_shippriority[mask]
    rev = revenue[mask]
    
    # Build composite group key: (l_orderkey, o_orderdate, o_shippriority)
    keys = torch.stack([lk.to(torch.int64), od.to(torch.int64), sp.to(torch.int64)], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    
    revenue_sum = torch.zeros(unique_keys.shape[0], dtype=rev.dtype, device=rev.device)
    revenue_sum.scatter_add_(0, inverse, rev)
    
    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)
    
    # ORDER BY revenue DESC, o_orderdate ASC LIMIT top_n
    n = unique_keys.shape[0]
    k = min(top_n, n)
    
    # Primary: revenue DESC; Secondary: o_orderdate ASC
    # Sort by secondary first (stable), then by primary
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
    
    Description: TPC-H Q3 - Shipping Priority. Joins customer, orders, lineitem;
                 filters by market segment and date predicates; aggregates revenue
                 per (orderkey, orderdate, shippriority); returns top-N by revenue.
                 Uses Triton for fused filter+revenue calculation (memory-bound optimization).
                 cuDF handles joins and string filtering; Triton handles bulk numeric operations.
    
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

    # Convert orderdate back to datetime64[s] for output
    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
