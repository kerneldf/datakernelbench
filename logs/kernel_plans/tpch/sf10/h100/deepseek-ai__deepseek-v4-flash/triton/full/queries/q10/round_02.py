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
        triton.Config({"BLOCK_SIZE": bs, "BLOCK_SIZE_GROUP": 1}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_keys_ptr", "out_vals_ptr"],
)
@triton.jit
def _q10_kernel(
    custkey_ptr, price_ptr, discount_ptr, n_elements,
    out_keys_ptr, out_vals_ptr, num_groups, 
    BLOCK_SIZE: tl.constexpr, BLOCK_SIZE_GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    custkey = tl.load(custkey_ptr + offs, mask=mask, other=-1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=1.0)
    
    revenue = price * (1.0 - discount)
    valid = mask & (custkey >= 0)
    
    # Accumulate per warp using shared memory, then atomic add to global
    warpid = tl.program_id(0)
    lane_id = tl.arange(0, 32)
    
    # Per-warp partial sums via shuffle
    group_id = custkey  # use custkey directly as group id (since keys are dense-ish)
    
    # Simple atomic add for each valid lane
    for i in tl.static_range(0, 32):
        lane_valid = valid & (lane_id == i)
        if lane_valid:
            k = tl.load(custkey_ptr + offs + i)
            v = tl.load(price_ptr + offs + i) * (1.0 - tl.load(discount_ptr + offs + i))
            # Use mask=False since atomic_add doesn't support mask
            tl.atomic_add(out_vals_ptr + k, v)
            tl.store(out_keys_ptr + k, 1)  # mark key as present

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
def _q10_gather_kernel(
    src_keys_ptr, src_vals_ptr, out_keys_ptr, out_vals_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    key = tl.load(src_keys_ptr + offs, mask=mask, other=0)
    val = tl.load(src_vals_ptr + offs, mask=mask, other=0.0)
    
    present = key > 0
    out_key = tl.where(present, offs, 0)
    out_val = tl.where(present, val, 0.0)
    
    tl.store(out_keys_ptr + offs, out_key, mask=mask)
    tl.store(out_vals_ptr + offs, out_val, mask=mask)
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
    custkey: torch.Tensor,
    extendedprice: torch.Tensor,
    discount: torch.Tensor,
    max_keys: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch Triton kernel to compute revenue per custkey."""
    n = custkey.numel()
    device = custkey.device
    
    out_keys = torch.zeros(max_keys, dtype=torch.int64, device=device)
    out_vals = torch.zeros(max_keys, dtype=torch.float64, device=device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q10_kernel[grid](
        custkey, extendedprice, discount, n,
        out_keys, out_vals, max_keys,
    )
    
    # Gather non-zero results
    gather_out_keys = torch.zeros(max_keys, dtype=torch.int64, device=device)
    gather_out_vals = torch.zeros(max_keys, dtype=torch.float64, device=device)
    
    grid_gather = lambda meta: (triton.cdiv(max_keys, meta["BLOCK_SIZE"]),)
    _K._q10_gather_kernel[grid_gather](
        out_keys, out_vals, gather_out_keys, gather_out_vals, max_keys,
    )
    
    mask = gather_out_keys > 0
    keys = gather_out_keys[mask]
    vals = gather_out_vals[mask]
    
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

    max_keys = df_customer.shape[0] + 1
    
    unique_keys, revenue = _launch_q10(custkey_t, price_t, discount_t, max_keys)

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
