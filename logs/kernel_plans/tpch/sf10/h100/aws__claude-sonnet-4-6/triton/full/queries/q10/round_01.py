import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import cupy as cp
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source: fused revenue aggregation per customer key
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
    price_ptr,       # float64 l_extendedprice
    discount_ptr,    # float64 l_discount
    out_ptr,         # float64 output per unique customer index
    custidx_ptr,     # int32  index into unique-keys array (0..n_uniq-1)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: project revenue = price*(1-discount) then atomic_add
    into per-customer accumulator indexed by custidx.
    Memory-bound on H100; single HBM pass over price/discount/custidx.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price    = tl.load(price_ptr    + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    cidx     = tl.load(custidx_ptr  + offs, mask=mask, other=0).to(tl.int32)

    revenue = tl.where(mask, price * (1.0 - discount), 0.0)

    # Scatter-add revenue into per-customer accumulator
    # Use atomic_add with mask to avoid spurious writes
    tl.atomic_add(out_ptr + cidx, revenue, mask=mask)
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


def _launch_revenue_scatter(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    custidx: torch.Tensor,
    n_unique: int,
) -> torch.Tensor:
    """
    Launch fused Triton kernel: compute revenue per row and atomic_add into
    per-customer accumulator. One HBM pass over price/discount/custidx.
    """
    n = l_extendedprice.numel()
    out = torch.zeros(n_unique, dtype=torch.float64, device=l_extendedprice.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q10_revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        out,
        custidx,
        n,
    )
    return out


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs on GPU:
    1. torch.unique to find unique customer keys and their inverse indices
    2. Fused Triton kernel for revenue = price*(1-discount) + atomic scatter-add
       into per-unique-customer accumulator (one HBM pass).
    Faster than eager scatter_add_ because the project+scatter is fused
    into a single kernel, halving HBM reads vs separate compute + scatter.
    """
    unique_keys, inverse = torch.unique(c_custkey, return_inverse=True)
    # inverse is int64 by default; kernel expects int32
    custidx = inverse.to(torch.int32)
    revenue = _launch_revenue_scatter(
        l_extendedprice, l_discount, custidx, int(unique_keys.shape[0])
    )
    return unique_keys, revenue


def run_query(
    tables: dict[str, cudf.DataFrame],
    orderdate_lo: str = "1993-10-01",
    orderdate_hi: str = "1994-01-01",
    returnflag_val: str = "R",
    top_n: int = 20,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT c_custkey, c_name,
               sum(l_extendedprice*(1-l_discount)) AS revenue,
               c_acctbal, n_name, c_address, c_phone, c_comment
        FROM customer, orders, lineitem, nation
        WHERE c_custkey=o_custkey AND l_orderkey=o_orderkey
          AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01'
          AND l_returnflag='R' AND c_nationkey=n_nationkey
        GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
        ORDER BY revenue DESC LIMIT 20;

    Description:
        TPC-H Q10 - Returned Item Reporting. Finds the top-N customers by
        revenue from returned line items within a quarter.

        Hot-path split:
        - cuDF: date-range filter on orders (int32 epoch days), returnflag
          filter on lineitem, hash joins (lineitem→orders→customer), all
          string/categorical columns stay in cuDF to avoid host transfers.
        - GPU (Triton): fused project + scatter-add kernel over the joined
          (price, discount, custidx) tensors. One HBM pass instead of two
          (eager project then scatter_add), saving ~1/3 of bandwidth on
          this memory-bound workload.
        - torch.topk for top-N selection.
        - cuDF: final joins to attach descriptive columns and format output.

    Params:
        tables (dict): must contain 'customer', 'orders', 'lineitem', 'nation'.
        orderdate_lo (str): inclusive lower bound for o_orderdate.
        orderdate_hi (str): exclusive upper bound for o_orderdate.
        returnflag_val (str): lineitem return flag filter value (default 'R').
        top_n (int): number of top customers to return (default 20).
    """
    df_customer = tables["customer"]
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation   = tables["nation"]

    # --- date bounds as int32 epoch days ---------------------------------
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # --- Filter orders by date (cuDF, stays on GPU) ----------------------
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_mask = (o_days >= lo_days) & (o_days < hi_days)
    orders_f = df_orders[orders_mask][["o_orderkey", "o_custkey"]]

    # --- Filter lineitem by returnflag (cuDF) ----------------------------
    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    # --- Join lineitem ↔ orders (cuDF hash join) -------------------------
    lo = lineitem_f.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey",
                          how="inner")

    # --- Join with customer to get c_custkey (cuDF) ----------------------
    # Only pull c_custkey for the tensor path; descriptive cols joined later.
    lo = lo.merge(
        df_customer[["c_custkey", "c_nationkey"]],
        left_on="o_custkey", right_on="c_custkey",
        how="inner",
    )

    # --- Tensorize for Triton kernel -------------------------------------
    custkey_t = torch.as_tensor(lo["c_custkey"].to_cupy(), dtype=torch.int64)
    price_t   = torch.as_tensor(lo["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t    = torch.as_tensor(lo["l_discount"].to_cupy(), dtype=torch.float64)

    # --- Fused project + scatter-add (Triton) ----------------------------
    unique_keys, revenue = _query_core(custkey_t, price_t, disc_t)

    # --- Top-N by revenue ------------------------------------------------
    k = min(int(top_n), int(revenue.shape[0]))
    top_rev, top_idx = torch.topk(revenue, k)
    top_keys = unique_keys[top_idx]

    # --- Build aggregation DataFrame -------------------------------------
    agg_df = cudf.DataFrame({
        "c_custkey": cudf.Series(cp.asarray(top_keys)),
        "revenue":   cudf.Series(cp.asarray(top_rev)),
    })

    # --- Join with customer for descriptive columns ----------------------
    cust_cols = df_customer[[
        "c_custkey", "c_name", "c_acctbal", "c_phone",
        "c_address", "c_comment", "c_nationkey",
    ]]
    agg_df = agg_df.merge(cust_cols, on="c_custkey", how="left")

    # --- Join with nation ------------------------------------------------
    agg_df = agg_df.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="c_nationkey", right_on="n_nationkey",
        how="left",
    )

    # --- Sort by revenue DESC and take top_n ----------------------------
    agg_df = agg_df.sort_values("revenue", ascending=False).head(int(top_n))

    # --- Build result in required column order --------------------------
    result = cudf.DataFrame({
        "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
        "c_name":    agg_df["c_name"].reset_index(drop=True),
        "revenue":   agg_df["revenue"].reset_index(drop=True),
        "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
        "n_name":    agg_df["n_name"].reset_index(drop=True),
        "c_address": agg_df["c_address"].reset_index(drop=True),
        "c_phone":   agg_df["c_phone"].reset_index(drop=True),
        "c_comment": agg_df["c_comment"].reset_index(drop=True),
    })
    return result
