import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source: fused revenue-per-customer scatter-add
# Hot path is memory-bound: load (key, price, discount), compute
# revenue = price*(1-discount), atomic_add into per-customer bucket.
# Single fused pass vs reference's separate elementwise + scatter_add_.
# IMPORTANT: reset_to_zero=["out_ptr"] is required with autotune +
# tl.atomic_add to prevent accumulation across autotuning config trials.
# ---------------------------------------------------------------------------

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
def _q10_revenue_kernel(
    custkey_ptr,       # int64 remapped keys [0, num_unique)
    price_ptr,         # float64
    discount_ptr,      # float64
    out_ptr,           # float64, size=num_unique, zeroed before first call
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused: load remapped key + price + discount, compute revenue,
    atomic_add into per-customer accumulator.
    One HBM pass; avoids a separate revenue_per_row temporary tensor.
    reset_to_zero ensures out_ptr is zeroed between autotune trials.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    key   = tl.load(custkey_ptr  + offs, mask=mask, other=0)
    price = tl.load(price_ptr    + offs, mask=mask, other=0.0)
    disc  = tl.load(discount_ptr + offs, mask=mask, other=0.0)

    revenue = tl.where(mask, price * (1.0 - disc), 0.0)

    # Scatter revenue into per-customer bucket
    tl.atomic_add(out_ptr + key, revenue, mask=mask)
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
    """
    Host-side launcher for Q10 revenue aggregation.

    Steps:
      1. torch.unique  → compact remapped keys (unavoidable for group-by)
      2. One Triton pass: fused revenue compute + per-customer atomic_add
         (replaces reference's separate revenue_per_row + scatter_add_)

    Why faster than reference:
    - Reference: elementwise multiply (kernel 1) -> scatter_add_ (kernel 2)
    - Here: ONE fused Triton kernel computes price*(1-disc) and atomically
      accumulates in the same pass — saving one full-column read and one
      temporary tensor allocation.
    - reset_to_zero=["out_ptr"] in autotune ensures correctness across trials.
    """
    # Remap keys to [0, num_unique) — required for indexed atomic_add
    unique_keys, inverse = torch.unique(c_custkey, return_inverse=True)
    num_unique = int(unique_keys.shape[0])

    # Output accumulator: zeroed fp64 (also reset by autotune between trials)
    out = torch.zeros(num_unique, dtype=torch.float64, device=c_custkey.device)

    n = int(c_custkey.numel())
    if n == 0:
        return unique_keys, out

    # inverse is int64 on CUDA
    inverse_i64 = inverse.to(torch.int64).contiguous()

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q10_revenue_kernel[grid](
        inverse_i64,
        l_extendedprice.contiguous(),
        l_discount.contiguous(),
        out,
        n,
    )
    return unique_keys, out


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-customer revenue using a fused Triton kernel.

    Runs entirely on GPU:
      - torch.unique for key deduplication (~1 pass, GPU)
      - _q10_revenue_kernel: fused multiply + atomic scatter (1 pass, GPU)

    Faster than reference because:
      - Avoids a separate elementwise revenue_per_row tensor (1 temporary saved)
      - Fuses project (price*(1-disc)) + scatter into one kernel launch
      - Single-pass over the joined table data
      - reset_to_zero=["out_ptr"] ensures correctness with autotune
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
