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
)
@triton.jit
def _q3_filter_project_kernel(
    l_orderkey_ptr,       # int64
    l_extendedprice_ptr,  # float64
    l_discount_ptr,       # float64
    l_shipdate_ptr,       # int32
    o_orderdate_ptr,      # int32
    o_shippriority_ptr,   # int32
    shipdate_lo,          # int32 scalar
    orderdate_hi,         # int32 scalar
    out_orderkey_ptr,     # int64 output
    out_revenue_ptr,      # float64 output
    out_orderdate_ptr,    # int32 output
    out_shippriority_ptr, # int32 output
    out_count_ptr,        # int32 atomic counter
    n_elements,           # int32
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load cheap filter columns first (int32, smaller)
    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=shipdate_lo)
    orderdate = tl.load(o_orderdate_ptr + offs, mask=mask, other=orderdate_hi)

    # Apply date predicates
    keep = mask & (shipdate > shipdate_lo) & (orderdate < orderdate_hi)

    # Conditionally load expensive columns only for rows that pass filter
    orderkey = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    shippriority = tl.load(o_shippriority_ptr + offs, mask=keep, other=0)

    # Compute revenue in registers
    revenue = price * (1.0 - discount)

    # Compact: use atomic counter to claim output slots
    # Count how many lanes pass in this block
    n_keep = tl.sum(tl.where(keep, 1, 0).to(tl.int32))

    # Claim a contiguous output slice via atomic_add on counter
    base = tl.atomic_add(out_count_ptr, n_keep)

    # Scatter surviving lanes into output using prefix sum within block
    lane_idx = tl.arange(0, BLOCK_SIZE)
    # Compute per-lane prefix (exclusive scan of keep)
    # Build a mask-based index: for each kept lane, its local rank
    keep_int = tl.where(keep, 1, 0).to(tl.int32)

    # Compute exclusive prefix sum manually via cumsum trick
    # We do a simple sequential prefix in BLOCK_SIZE steps using static range
    # For compaction, use: out_pos = base + cumsum(keep)[i] - 1 for kept lanes
    # Triton doesn't have direct exclusive scan, so we use cumsum and subtract 1
    cumsum = tl.cumsum(keep_int, axis=0)  # inclusive
    out_pos = base + cumsum - 1  # 0-indexed position for each kept lane

    # Write only for lanes that pass filter
    tl.store(out_orderkey_ptr + out_pos, orderkey, mask=keep)
    tl.store(out_revenue_ptr + out_pos, revenue, mask=keep)
    tl.store(out_orderdate_ptr + out_pos, orderdate, mask=keep)
    tl.store(out_shippriority_ptr + out_pos, shippriority, mask=keep)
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


def _launch_filter_project(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_shippriority: torch.Tensor,
    shipdate_lo_days: int,
    orderdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused Triton kernel: filter rows by date predicates + project revenue.
    One HBM pass: loads int32 dates first (cheap), then conditionally loads
    float64 price/discount only for passing rows. Writes compact output.
    Returns: (orderkey, revenue, orderdate, shippriority) for passing rows.
    """
    n = l_orderkey.numel()
    device = l_orderkey.device

    # Pre-allocate output buffers (worst case: all rows pass)
    out_orderkey = torch.empty(n, dtype=torch.int64, device=device)
    out_revenue = torch.empty(n, dtype=torch.float64, device=device)
    out_orderdate = torch.empty(n, dtype=torch.int32, device=device)
    out_shippriority = torch.empty(n, dtype=torch.int32, device=device)
    out_count = torch.zeros(1, dtype=torch.int32, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q3_filter_project_kernel[grid](
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        shipdate_lo_days,
        orderdate_hi_days,
        out_orderkey,
        out_revenue,
        out_orderdate,
        out_shippriority,
        out_count,
        n,
    )

    # Trim to actual count
    count = int(out_count.item())
    return (
        out_orderkey[:count],
        out_revenue[:count],
        out_orderdate[:count],
        out_shippriority[:count],
    )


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
    Optimized TPC-H Q3 core using a fused Triton filter+project kernel.

    What runs where:
    - Triton kernel (_q3_filter_project_kernel): one fused HBM pass over input
      columns; applies date predicates in registers, conditionally loads expensive
      float64 columns only for rows that pass (low selectivity optimization),
      computes revenue = price*(1-discount), compacts output via atomic counter
      + intra-block prefix sum.
    - PyTorch eager: GROUP BY via torch.unique + scatter_add, top-N via
      two stable argsorts. These operate on the filtered (much smaller) dataset.

    Why faster:
    - Reference: mask materializes ALL columns (5 tensors), then computes revenue
      separately. Triton fuses these into ONE pass with conditional fp64 loads.
    - For TPC-H Q3 with date predicates, selectivity is ~10-20% of joined rows,
      so conditional loading of float64 columns saves ~80% of those bytes.
    - Single kernel launch vs. multiple eager ops for the filter+project stage.
    """
    # Phase 1: Fused filter + revenue projection (Triton)
    lk, rev, od, sp = _launch_filter_project(
        l_orderkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        o_orderdate_days,
        o_shippriority,
        shipdate_lo_days,
        orderdate_hi_days,
    )

    if lk.numel() == 0:
        empty_lk = torch.empty(0, dtype=torch.int64, device=l_orderkey.device)
        empty_rev = torch.empty(0, dtype=torch.float64, device=l_orderkey.device)
        empty_od = torch.empty(0, dtype=torch.int32, device=l_orderkey.device)
        empty_sp = torch.empty(0, dtype=torch.int32, device=l_orderkey.device)
        return empty_lk, empty_rev, empty_od, empty_sp

    # Phase 2: GROUP BY (l_orderkey, o_orderdate, o_shippriority) via unique + scatter_add
    keys = torch.stack([lk.to(torch.int64), od.to(torch.int64), sp.to(torch.int64)], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)

    revenue_sum = torch.zeros(unique_keys.shape[0], dtype=rev.dtype, device=rev.device)
    revenue_sum.scatter_add_(0, inverse, rev)

    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)

    # Phase 3: ORDER BY revenue DESC, o_orderdate ASC LIMIT top_n
    n = unique_keys.shape[0]
    k = min(top_n, n)

    # Sort by secondary key (o_orderdate ASC) first (stable), then by primary (revenue DESC)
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
