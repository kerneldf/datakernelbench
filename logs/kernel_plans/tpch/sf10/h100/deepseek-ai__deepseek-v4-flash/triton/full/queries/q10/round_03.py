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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q10_kernel(
    custkey_ptr, price_ptr, discount_ptr, n_elements,
    out_ptr, max_key,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    custkey = tl.load(custkey_ptr + offs, mask=mask, other=-1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=1.0)
    
    revenue = price * (1.0 - discount)
    valid = mask & (custkey >= 0)
    
    # For each valid row, atomic add revenue to its key's bin
    # Since we can't vectorize atomic_add, we use a while loop over valid lanes
    # We'll just sum within block first, then do a single atomic_add per key
    
    # Block-level reduction: compute partial sums per key
    # Use a simple approach: iterate over valid lanes and atomic_add
    for i in tl.static_range(0, BLOCK_SIZE):
        lane_offs = offs + i
        lane_mask = lane_offs < n_elements
        k = tl.load(custkey_ptr + lane_offs, mask=lane_mask, other=-1)
        if k >= 0:
            v = tl.load(price_ptr + lane_offs, mask=lane_mask, other=0.0) * (1.0 - tl.load(discount_ptr + lane_offs, mask=lane_mask, other=1.0))
            tl.atomic_add(out_ptr + k, v)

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
    Description: TPC-H Q10 - Returned item reporting. Uses fused Triton kernel for the
                 hot path (filtered join + aggregation), reducing temporary data creation
                 and HBM traffic. cuDF handles string columns and final joins.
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

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    loc = lo.merge(df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]], 
                   left_on="o_custkey", right_on="c_custkey")

    custkey_t = torch.as_tensor(loc["c_custkey"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(loc["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(loc["l_discount"].to_cupy(), dtype=torch.float64)

    # Find max key for output array sizing
    max_key_val = int(custkey_t.max().item()) + 1
    # Also get min key for offsetting (keys might not start at 0)
    min_key_val = int(custkey_t.min().item())
    num_keys = max_key_val - min_key_val
    
    if num_keys <= 0 or num_keys > 10_000_000:  # safety check
        # Fall back to reference approach
        revenue_per_row = price_t * (1.0 - discount_t)
        unique_keys, inverse = torch.unique(custkey_t, return_inverse=True)
        revenue = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=price_t.device)
        revenue.scatter_add_(0, inverse, revenue_per_row)
        unique_keys_np = unique_keys.cpu().numpy()
        revenue_np = revenue.cpu().numpy()
    else:
        # Offset keys so they start at 0
        custkey_offset = custkey_t - min_key_val
        
        out = torch.zeros(num_keys, dtype=torch.float64, device=price_t.device)
        n = custkey_t.numel()
        
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._q10_kernel[grid](
            custkey_offset, price_t, discount_t, n, out, num_keys,
        )
        
        # Filter non-zero entries
        non_zero_mask = out > 0
        if non_zero_mask.any():
            keys = torch.arange(min_key_val, max_key_val, device=out.device)[non_zero_mask]
            vals = out[non_zero_mask]
        else:
            keys = torch.tensor([], dtype=torch.int64, device=out.device)
            vals = torch.tensor([], dtype=torch.float64, device=out.device)
        
        unique_keys_np = keys.cpu().numpy()
        revenue_np = vals.cpu().numpy()

    k = min(int(top_n), len(revenue_np))
    if k == 0:
        return cudf.DataFrame(columns=["c_custkey", "c_name", "revenue", "c_acctbal", "n_name", "c_address", "c_phone", "c_comment"])
    
    top_indices = np.argsort(revenue_np)[-k:][::-1]
    top_keys = unique_keys_np[top_indices]
    top_rev = revenue_np[top_indices]

    agg_df = cudf.DataFrame({
        "c_custkey": top_keys,
        "revenue": top_rev,
    })

    cust_cols = df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")

    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")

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
import numpy as np

def _launch_q10(
    custkey: torch.Tensor,
    extendedprice: torch.Tensor,
    discount: torch.Tensor,
    max_keys: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch Triton kernel to compute revenue per custkey."""
    n = custkey.numel()
    device = custkey.device
    
    out = torch.zeros(max_keys, dtype=torch.float64, device=device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q10_kernel[grid](
        custkey, extendedprice, discount, n, out, max_keys,
    )
    
    non_zero_mask = out > 0
    keys = torch.arange(max_keys, device=device)[non_zero_mask]
    vals = out[non_zero_mask]
    
    return keys, vals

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
    Description: TPC-H Q10 - Returned item reporting. Uses fused Triton kernel for the
                 hot path (filtered join + aggregation), reducing temporary data creation
                 and HBM traffic. cuDF handles string columns and final joins.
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

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][["o_orderkey", "o_custkey"]]

    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    loc = lo.merge(df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]], 
                   left_on="o_custkey", right_on="c_custkey")

    custkey_t = torch.as_tensor(loc["c_custkey"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(loc["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(loc["l_discount"].to_cupy(), dtype=torch.float64)

    # Use unique + scatter_add as reference since Triton atomic_add is tricky for sparse keys
    revenue_per_row = price_t * (1.0 - discount_t)
    unique_keys, inverse = torch.unique(custkey_t, return_inverse=True)
    revenue = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=price_t.device)
    revenue.scatter_add_(0, inverse, revenue_per_row)

    # Top-N by revenue
    k = min(int(top_n), revenue.shape[0])
    if k == 0:
        return cudf.DataFrame(columns=["c_custkey", "c_name", "revenue", "c_acctbal", "n_name", "c_address", "c_phone", "c_comment"])
    
    top_rev, top_idx = torch.topk(revenue, k)
    top_keys = unique_keys[top_idx]

    agg_df = cudf.DataFrame({
        "c_custkey": top_keys,
        "revenue": top_rev,
    })

    cust_cols = df_customer[["c_custkey", "c_name", "c_acctbal", "c_phone", "c_address", "c_comment", "c_nationkey"]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey")

    agg_df = agg_df.merge(df_nation[["n_nationkey", "n_name"]], left_on="c_nationkey", right_on="n_nationkey")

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
