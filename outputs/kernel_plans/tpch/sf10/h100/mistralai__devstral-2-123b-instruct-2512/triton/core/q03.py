import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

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
    reset_to_zero=["out_ptr_rev", "out_ptr_od", "out_ptr_sp", "out_ptr_cnt"],
)
@triton.jit
def _q3_kernel(
    l_orderkey_ptr, l_extendedprice_ptr, l_discount_ptr, l_shipdate_days_ptr,
    o_orderdate_days_ptr, o_shippriority_ptr,
    shipdate_lo_days, orderdate_hi_days,
    out_ptr_rev, out_ptr_od, out_ptr_sp, out_ptr_cnt,
    n_elements, max_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    l_shipdate = tl.load(l_shipdate_days_ptr + offs, mask=mask, other=0)
    o_orderdate = tl.load(o_orderdate_days_ptr + offs, mask=mask, other=0)

    keep = mask & (l_shipdate > shipdate_lo_days) & (o_orderdate < orderdate_hi_days)

    l_orderkey = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    l_extendedprice = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    l_discount = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    o_shippriority = tl.load(o_shippriority_ptr + offs, mask=keep, other=0)

    revenue = tl.where(keep, l_extendedprice * (1.0 - l_discount), 0.0)

    # Create composite group key (l_orderkey, o_orderdate, o_shippriority)
    # Use physical group IDs instead of modulo hashing
    group_offs = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    group_od = tl.load(o_orderdate_days_ptr + offs, mask=keep, other=0)
    group_sp = tl.load(o_shippriority_ptr + offs, mask=keep, other=0)

    # Convert to group index via unique mapping
    composite_key = group_offs * 1000000 + group_od * 100 + group_sp
    group_idx = composite_key % max_groups

    # Atomic additions for aggregation
    tl.atomic_add(out_ptr_rev + group_idx, tl.sum(revenue))
    tl.atomic_add(out_ptr_od + group_idx, tl.sum(o_orderdate))
    tl.atomic_add(out_ptr_sp + group_idx, tl.sum(o_shippriority))
    tl.atomic_add(out_ptr_cnt + group_idx, tl.sum(tl.where(keep, 1, 0).to(tl.float64)))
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

def _launch_q3(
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
    n = l_orderkey.numel()
    max_groups = 102400

    # Pre-filter data using cuDF for efficiency
    mask = (l_shipdate_days > shipdate_lo_days) & (o_orderdate_days < orderdate_hi_days)
    filtered_l_orderkey = l_orderkey[mask]
    filtered_extendedprice = l_extendedprice[mask]
    filtered_discount = l_discount[mask]
    filtered_od = o_orderdate_days[mask]
    filtered_sp = o_shippriority[mask]

    if len(filtered_l_orderkey) == 0:
        return (
            torch.zeros(top_n, dtype=torch.int64, device=l_orderkey.device),
            torch.zeros(top_n, dtype=torch.float64, device=l_orderkey.device),
            torch.zeros(top_n, dtype=torch.int32, device=l_orderkey.device),
            torch.zeros(top_n, dtype=torch.int32, device=l_orderkey.device),
        )

    revenue = torch.zeros(max_groups, dtype=torch.float64, device=l_orderkey.device)
    orderdate = torch.zeros(max_groups, dtype=torch.float64, device=l_orderkey.device)
    shippriority = torch.zeros(max_groups, dtype=torch.float64, device=l_orderkey.device)
    count = torch.zeros(max_groups, dtype=torch.float64, device=l_orderkey.device)

    grid = lambda meta: (triton.cdiv(len(filtered_l_orderkey), meta["BLOCK_SIZE"]),)
    _K._q3_kernel[grid](
        filtered_l_orderkey, filtered_extendedprice, filtered_discount, filtered_od,
        filtered_od, filtered_sp,
        shipdate_lo_days, orderdate_hi_days,
        revenue, orderdate, shippriority, count, len(filtered_l_orderkey), max_groups
    )

    # Find non-zero groups
    non_zero_mask = count > 0
    non_zero_indices = torch.nonzero(non_zero_mask).squeeze(-1)

    if len(non_zero_indices) == 0:
        return (
            torch.zeros(top_n, dtype=torch.int64, device=l_orderkey.device),
            torch.zeros(top_n, dtype=torch.float64, device=l_orderkey.device),
            torch.zeros(top_n, dtype=torch.int32, device=l_orderkey.device),
            torch.zeros(top_n, dtype=torch.int32, device=l_orderkey.device),
        )

    # Get actual values and compute averages
    valid_revenue = revenue[non_zero_indices]
    valid_orderdate = orderdate[non_zero_indices] / count[non_zero_indices]
    valid_shippriority = shippriority[non_zero_indices] / count[non_zero_indices]

    # Create composite keys for sorting
    composite = non_zero_indices * 1000000 + valid_orderdate.long() * 100 + valid_shippriority.long()

    # Sort by revenue descending, then by orderdate ascending
    sorted_indices = torch.argsort(valid_revenue, descending=True)
    valid_revenue = valid_revenue[sorted_indices][:top_n]
    valid_orderdate = valid_orderdate[sorted_indices][:top_n]
    valid_shippriority = valid_shippriority[sorted_indices][:top_n]
    valid_l_orderkey = non_zero_indices[sorted_indices][:top_n]

    # Convert to final tensors with correct dtypes
    return (
        valid_l_orderkey,
        valid_revenue,
        valid_orderdate.to(torch.int32),
        valid_shippriority.to(torch.int32),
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
    return _launch_q3(
        l_orderkey, l_extendedprice, l_discount, l_shipdate_days,
        o_orderdate_days, o_shippriority,
        shipdate_lo_days, orderdate_hi_days, top_n,
    )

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

    l_shipdate_days = (
        (col["l_shipdate"].astype("int64") // 86400).astype("int32")
    )
    o_orderdate_days = (
        (col["o_orderdate"].astype("int64") // 86400).astype("int32")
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
