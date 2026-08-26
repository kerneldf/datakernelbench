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
    index_map_ptr, revenue_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    custkey = tl.load(custkey_ptr + offs, mask=mask, other=0)
    extprice = tl.load(extprice_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    rev_val = extprice * (1.0 - discount)

    # Binary search in the index map to find the position for this customer key
    # index_map layout: [num_unique, key0, idx0, key1, idx1, ...]
    num_unique = tl.load(index_map_ptr)
    idx = 0
    low = 0
    high = num_unique - 1

    # Perform binary search for each customer key
    for _ in range(20):  # 20 iterations should cover up to 1M items
        mid = (low + high) // 2
        map_key = tl.load(index_map_ptr + 1 + mid * 2, mask=(low <= high) & (mid >= 0) & (mid < num_unique), other=-1)
        idx = tl.load(index_map_ptr + 2 + mid * 2, mask=(low <= high) & (mid >= 0) & (mid < num_unique) & (map_key == custkey), other=0)

        # Update search bounds
        low = tl.where(map_key < custkey, mid + 1, low)
        high = tl.where(map_key > custkey, mid - 1, high)
        low = tl.where(low > high, 999999, low)  # Mark as invalid if not found

    valid = mask & (low <= high) & (idx != 0)
    tl.atomic_add(revenue_ptr + idx, tl.sum(tl.where(valid, rev_val, 0.0)))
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
                 via a fused Triton kernel that uses binary search in an index map to properly handle
                 non-contiguous customer keys.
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

    # Create proper mapping using unique sorted customer keys in joined data
    unique_custkeys = torch.unique(torch.as_tensor(lo["o_custkey"].to_cupy(), dtype=torch.int64, device="cuda"))

    # Create index map: [num_unique, key0, idx0, key1, idx1, ...]
    index_map = torch.zeros(1 + 2 * unique_custkeys.numel(), dtype=torch.int32, device="cuda")
    index_map[0] = unique_custkeys.numel()
    index_map[1::2] = unique_custkeys.to(torch.int32)
    index_map[2::2] = torch.arange(unique_custkeys.numel(), dtype=torch.int32, device="cuda")

    custkey_gpu = torch.as_tensor(lo["o_custkey"].to_cupy(), dtype=torch.int64, device="cuda")
    extprice_gpu = torch.as_tensor(lo["l_extendedprice"].to_cupy(), dtype=torch.float64, device="cuda")
    discount_gpu = torch.as_tensor(lo["l_discount"].to_cupy(), dtype=torch.float64, device="cuda")

    revenue_gpu = torch.zeros(unique_custkeys.numel(), dtype=torch.float64, device="cuda")

    n = custkey_gpu.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._aggrevo_rev_kernel[grid](
        custkey_gpu, extprice_gpu, discount_gpu,
        index_map, revenue_gpu,
        n,
    )

    top_rev, top_idx = torch.topk(revenue_gpu, min(int(top_n), revenue_gpu.numel()))
    top_keys = unique_custkeys[top_idx]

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
