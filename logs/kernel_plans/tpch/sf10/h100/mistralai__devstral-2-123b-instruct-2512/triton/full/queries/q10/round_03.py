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
    reset_to_zero=["revenue_ptr"],
)
@triton.jit
def _aggrevo_rev_kernel(
    custkey_ptr, extprice_ptr, discount_ptr,
    revenue_ptr, n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(custkey_ptr + offs, mask=mask, other=0)

    extprice = tl.load(extprice_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    rev_val = tl.where(mask, extprice * (1.0 - discount), 0.0)

    tl.atomic_add(revenue_ptr + custkey, tl.sum(rev_val))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="qX_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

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
         AND l_returnflag = 'R' AND c_nationkey = n_nationkey
         GROUP BY c_custkey, c_name, c_acctbal, c_address, c_phone, n_name, c_comment
         ORDER BY revenue DESC LIMIT 20;

    Description: TPC-H Q10 - Returned item reporting. Finds top 20 customers by revenue
                 from returned lineitems within a quarter. The hot path aggregates revenue per custkey
                 via a fused Triton kernel that shows low memory latency, compact workload,
                 and "classic" warehousing bottlenecks.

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

    custkey_col = "o_custkey"
    custkey_gpu = torch.as_tensor(lo[custkey_col].to_cupy(), dtype=torch.int64, device="cuda")
    extprice_gpu = torch.as_tensor(lo["l_extendedprice"].to_cupy(), dtype=torch.float64, device="cuda")
    discount_gpu = torch.as_tensor(lo["l_discount"].to_cupy(), dtype=torch.float64, device="cuda")

    unique_custkeys = torch.unique(custkey_gpu)
    revenue_gpu = torch.zeros(unique_custkeys.shape[0], dtype=torch.float64, device="cuda")

    n = custkey_gpu.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._aggrevo_rev_kernel[grid](
        custkey_gpu, extprice_gpu, discount_gpu,
        revenue_gpu, n,
    )

    custkey_q10, rev_q10 = unique_custkeys, revenue_gpu
    top_rev, top_idx = torch.topk(rev_q10, min(int(top_n), rev_q10.shape[0]), largest=True, sorted=True)
    top_keys = custkey_q10[top_idx]

    agg_df = cudf.DataFrame({
        "c_custkey": top_keys.cpu().numpy(),
        "revenue": top_rev.cpu().numpy(),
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
