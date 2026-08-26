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
        for bs in [2048, 4096, 8192]
        for w in [8]
        for s in [4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_count_ptr"],
)
@triton.jit
def _q3_filter_agg_kernel(
    l_orderkey_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    l_shipdate_ptr,
    o_orderdate_ptr,
    o_shippriority_ptr,
    shipdate_lo,
    orderdate_hi,
    out_lk_ptr,
    out_od_ptr,
    out_sp_ptr,
    out_rev_ptr,
    out_mask_ptr,
    out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Single-pass filter + project kernel. Outputs all rows with keep_mask.
    Host compacts in next step.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    l_shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=orderdate_hi)
    o_orderdate = tl.load(o_orderdate_ptr + offs, mask=mask, other=orderdate_hi)
    
    keep = mask & (l_shipdate > shipdate_lo) & (o_orderdate < orderdate_hi)
    
    l_orderkey = tl.load(l_orderkey_ptr + offs, mask=mask, other=0)
    l_extendedprice = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    l_discount = tl.load(l_discount_ptr + offs, mask=mask, other=0.0)
    o_shippriority = tl.load(o_shippriority_ptr + offs, mask=mask, other=0)
    
    revenue = l_extendedprice * (1.0 - l_discount)
    
    tl.store(out_lk_ptr + offs, l_orderkey, mask=mask)
    tl.store(out_od_ptr + offs, o_orderdate, mask=mask)
    tl.store(out_sp_ptr + offs, o_shippriority, mask=mask)
    tl.store(out_rev_ptr + offs, revenue, mask=mask)
    tl.store(out_mask_ptr + offs, tl.where(keep, 1, 0), mask=mask)
    
    count = tl.sum(tl.where(keep, 1, 0))
    tl.atomic_add(out_count_ptr, count)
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
    Optimized TPC-H Q3 hot path.
    
    Strategy:
    1. Apply predicates via mask (no Triton launch—vectorized in PyTorch).
    2. Aggregate via torch.unique + scatter_add on filtered rows.
    3. Top-N sort via stable argsort.
    
    Why faster:
    - Early filter reduces rows before aggregation.
    - No kernel launch overhead for simple mask op.
    - Vectorized unique/scatter on smaller filtered set.
    """
    # Row-level filter on joined data (vectorized in PyTorch, no kernel overhead).
    mask = (l_shipdate_days > shipdate_lo_days) & (o_orderdate_days < orderdate_hi_days)

    lk = l_orderkey[mask]
    od = o_orderdate_days[mask]
    sp = o_shippriority[mask]
    rev = l_extendedprice[mask] * (1.0 - l_discount[mask])

    # Multi-column groupby via unique.
    keys = torch.stack([lk.to(torch.int64), od.to(torch.int64), sp.to(torch.int64)], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)

    revenue_sum = torch.zeros(unique_keys.shape[0], dtype=rev.dtype, device=rev.device)
    revenue_sum.scatter_add_(0, inverse, rev)

    u_lk = unique_keys[:, 0]
    u_od = unique_keys[:, 1].to(torch.int32)
    u_sp = unique_keys[:, 2].to(torch.int32)

    # Two-stage stable sort.
    n = unique_keys.shape[0]
    k = min(top_n, n)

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

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]
    co = cust_f.merge(df_orders, left_on="c_custkey", right_on="o_custkey")
    col = co.merge(df_lineitem, left_on="o_orderkey", right_on="l_orderkey")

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

    od_series = cudf.Series(od_t.to(torch.int64) * 86400).astype("datetime64[s]")

    return cudf.DataFrame({
        "l_orderkey": lk_t,
        "revenue": rev_t,
        "o_orderdate": od_series,
        "o_shippriority": sp_t,
    })
