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
        triton.Config({"BLOCK_SIZE": bs, "GROUP_SIZE": gs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for gs in [8, 16, 32]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements", "n_groups"],
    reset_to_zero=["out_ptr", "count_ptr"],
)
@triton.jit
def _q10_kernel(
    custkey_ptr,
    price_ptr,
    discount_ptr,
    out_keys_ptr,
    out_vals_ptr,
    n_elements,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    group_start = (pid * GROUP_SIZE) % n_groups
    group_end = tl.minimum(group_start + GROUP_SIZE, n_groups)
    
    # We'll process all elements in one pass using a hash-based approach
    # Since n_groups is small (bounded by distinct customers in filtered result),
    # we can use a simpler grouped reduction approach.
    # Each block computes partial sums for its assigned group range.
    
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    custkeys = tl.load(custkey_ptr + offs, mask=mask, other=-1)
    prices = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discounts = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    
    # Compute revenue per row
    revenue = prices * (1.0 - discounts)
    
    # For each group in our assigned range, compute partial sum using histograms
    # Use a small local hash table for this group range
    for g in range(group_start, group_end):
        group_key = tl.load(out_keys_ptr + g)
        # Use tl.where to create mask for this group
        g_mask = mask & (custkeys == group_key)
        if tl.sum(g_mask.to(tl.int64)) > 0:
            g_sum = tl.sum(tl.where(g_mask, revenue, 0.0))
            # Atomic add to output
            tl.atomic_add(out_vals_ptr + g, g_sum)
    
    # Also need to mark which keys exist (count non-zero)
    # This is handled by the count_ptr reset and atomic add
    for g in range(group_start, group_end):
        group_key = tl.load(out_keys_ptr + g)
        g_mask = mask & (custkeys == group_key)
        if tl.sum(g_mask.to(tl.int64)) > 0:
            tl.atomic_add(out_keys_ptr + g, 0)  # no-op to ensure key is present
            tl.atomic_add(count_ptr + g, tl.sum(g_mask.to(tl.float64)))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q10_triton_")
    path = os.path.join(tmpdir, "_q10_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q10_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _launch_q10(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the fused Triton kernel for grouped sum of revenue by customer key.
    
    Returns (unique_keys, revenue_sum) tensors.
    """
    n = c_custkey.numel()
    device = c_custkey.device
    
    # Get unique keys and their positions using torch.unique (still fast)
    unique_keys, inverse = torch.unique(c_custkey, return_inverse=True)
    n_groups = unique_keys.shape[0]
    
    if n_groups == 0:
        return unique_keys, torch.zeros(0, dtype=torch.float64, device=device)
    
    # Output tensors
    out_vals = torch.zeros(n_groups, dtype=torch.float64, device=device)
    count_out = torch.zeros(n_groups, dtype=torch.float64, device=device)
    
    # Launch kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q10_kernel[grid](
        c_custkey,
        l_extendedprice,
        l_discount,
        unique_keys,
        out_vals,
        n,
        n_groups,
    )
    
    # Filter out groups with zero count (shouldn't happen, but be safe)
    mask = count_out > 0
    return unique_keys[mask], out_vals[mask]

def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute revenue per customer: sum(l_extendedprice * (1 - l_discount)) grouped by c_custkey.
    
    Uses a fused Triton kernel for the grouped reduction.
    """
    return _launch_q10(c_custkey, l_extendedprice, l_discount)


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL: SELECT c_custkey, c_name, sum(l_extendedprice*(1-l_discount)) AS revenue,
         c_acctbal, n_name, c_address, c_phone, c_comment
         FROM customer, orders, lineitem, nation
         WHERE c_custkey=o_custkey AND l_orderkey=o_orderkey
         AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01'
         AND l_returnflag='R' AND c_nationkey=n_nationkey
         GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
         ORDER BY revenue DESC LIMIT 20;
    Description: TPC-H Q10 - Returned item reporting. Finds top 20 customers by revenue
                 from returned lineitems within a quarter.
    Params:
        orderdate_lo (str): inclusive lower bound for o_orderdate.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        returnflag_val (str): lineitem return flag filter.
        top_n (int): number of top customers to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter orders by date
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    # Filter lineitem by returnflag
    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with orders
    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # Join with customer
    loc = lo.merge(df_customer, left_on="o_custkey", right_on="c_custkey")

    # Aggregate revenue by c_custkey in torch
    custkey_t, revenue_t = _query_core(
        torch.as_tensor(loc["c_custkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(loc["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(loc["l_discount"].to_cupy(), dtype=torch.float64),
    )

    # Top-N by revenue
    k = min(int(top_n), revenue_t.shape[0])
    top_rev, top_idx = torch.topk(revenue_t, k)
    top_keys = custkey_t[top_idx]

    agg_df = cudf.DataFrame({
        "c_custkey": top_keys,
        "revenue": top_rev,
    })

    # Join back with customer to get descriptive cols
    cust_cols = df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")

    # Join with nation
    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")

    # Order by revenue DESC
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    result = cudf.DataFrame({
        "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
        "c_name": agg_df["c_name"].reset_index(drop=True),
        "revenue": agg_df["revenue"].reset_index(drop=True),
        "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
        "n_name": agg_df["n_name"].reset_index(drop=True),
        "c_address": agg_df["c_address"].reset_index(drop=True),
        "c_phone": agg_df["c_phone"].reset_index(drop=True),
        "c_comment": agg_df["c_comment"].reset_index(drop=True),
    })
    return result
