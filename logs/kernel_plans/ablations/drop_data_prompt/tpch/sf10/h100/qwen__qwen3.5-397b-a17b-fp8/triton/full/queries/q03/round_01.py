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
        for s in [3, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["counter_ptr"],
)
@triton.jit
def _compact_kernel(
    lk_ptr, od_ptr, sp_ptr, price_ptr, disc_ptr, shipdate_ptr, orderdate_ptr,
    out_lk_ptr, out_od_ptr, out_sp_ptr, out_rev_ptr,
    counter_ptr,
    shipdate_lo, orderdate_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load inputs
    lk = tl.load(lk_ptr + offs, mask=mask, other=0)
    od = tl.load(od_ptr + offs, mask=mask, other=0)
    sp = tl.load(sp_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=0)
    orderdate = tl.load(orderdate_ptr + offs, mask=mask, other=0)
    
    # Filter predicates
    # l_shipdate > shipdate_lo AND o_orderdate < orderdate_hi
    keep = mask & (shipdate > shipdate_lo) & (orderdate < orderdate_hi)
    
    # Project revenue
    rev = price * (1.0 - disc)
    
    # Compaction logic
    keep_int = keep.to(tl.int32)
    block_count = tl.sum(keep_int)
    
    # Atomic add to get block start offset
    # counter_ptr is int64
    block_start = tl.atomic_add(counter_ptr, block_count)
    
    # Local offsets for valid threads
    # cumsum gives 1, 2, 3... for valid threads. Subtract 1 for 0-based index.
    local_offsets = tl.cumsum(keep_int, axis=0) - 1
    
    # Global write offsets
    write_offs = block_start + local_offsets
    
    # Store valid data
    # Use 'keep' as mask for store
    tl.store(out_lk_ptr + write_offs, lk, mask=keep)
    tl.store(out_od_ptr + write_offs, od, mask=keep)
    tl.store(out_sp_ptr + write_offs, sp, mask=keep)
    tl.store(out_rev_ptr + write_offs, rev, mask=keep)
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
    Fused filter + project + compact using Triton, followed by PyTorch group/sort.
    Reduces HBM traffic by avoiding intermediate masked tensors.
    """
    n = l_orderkey.numel()
    device = l_orderkey.device
    
    # Output buffers (worst case size = n)
    out_lk = torch.empty(n, dtype=torch.int64, device=device)
    out_od = torch.empty(n, dtype=torch.int32, device=device)
    out_sp = torch.empty(n, dtype=torch.int32, device=device)
    out_rev = torch.empty(n, dtype=torch.float64, device=device)
    
    # Counter for compaction
    counter = torch.zeros(1, dtype=torch.int64, device=device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._compact_kernel[grid](
        l_orderkey, o_orderdate_days, o_shippriority,
        l_extendedprice, l_discount, l_shipdate_days, o_orderdate_days,
        out_lk, out_od, out_sp, out_rev,
        counter,
        shipdate_lo_days, orderdate_hi_days,
        n,
    )
    
    valid_count = counter.item()
    
    if valid_count == 0:
        # Return empty tensors with correct dtypes
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
        )
    
    # Slice to valid count
    lk = out_lk[:valid_count]
    od = out_od[:valid_count]
    sp = out_sp[:valid_count]
    rev = out_rev[:valid_count]
    
    # Group By: (l_orderkey, o_orderdate, o_shippriority)
    # Stack keys for unique
    keys = torch.stack([lk.to(torch.int64), od.to(torch.int64), sp.to(torch.int64)], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    
    # Aggregate revenue
    revenue_sum = torch.zeros(unique_keys.shape[0], dtype=rev.dtype, device=rev.device)
    revenue_sum.scatter_add_(0, inverse, rev)
    
    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)
    
    # Sort: revenue DESC, o_orderdate ASC
    n_groups = unique_keys.shape[0]
    k = min(top_n, n_groups)
    
    # Stable sort by secondary key first (o_orderdate ASC)
    idx_sec = torch.argsort(u_od, stable=True)
    rev_s = revenue_sum[idx_sec]
    lk_s = u_lk[idx_sec]
    od_s = u_od[idx_sec]
    sp_s = u_sp[idx_sec]
    
    # Stable sort by primary key (revenue DESC)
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
    Description: TPC-H Q3 - Shipping Priority. Optimized with Triton fused filter+project+compact
                 kernel to reduce HBM traffic before grouping and sorting in PyTorch.
                 Joins are performed in cuDF; hot path scan/aggregation is on GPU tensors.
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
