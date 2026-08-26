import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q10_scatter_revenue_kernel(
    custkey_ptr,
    price_ptr,
    discount_ptr,
    revenue_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    custkey = tl.load(custkey_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)

    revenue = price * (1.0 - discount)
    tl.atomic_add(revenue_out_ptr + custkey, revenue, sem="relaxed", mask=mask)
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q10_triton_")
    path = os.path.join(tmpdir, "_q10_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q10_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton Q10 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _to_torch(series: Any, dtype: torch.dtype) -> torch.Tensor:
    """Convert a cuDF column to a CUDA torch tensor without host-row materialization."""
    return torch.as_tensor(series.to_cupy(), dtype=dtype)


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    n_customer_slots: int,
    block_size: int = 256,
) -> torch.Tensor:
    """
    GPU/Triton path: compute revenue and aggregate directly into a dense customer-key array.

    This replaces the reference PyTorch unique + inverse + scatter_add grouping with one
    Triton pass over the joined rows. The scan is memory/atomic-bound; fusing projection
    `l_extendedprice * (1 - l_discount)` with the customer aggregation avoids materializing
    per-row revenue and avoids the expensive variable-cardinality unique operation.
    """
    revenue = torch.zeros(
        int(n_customer_slots),
        dtype=torch.float64,
        device=c_custkey.device,
    )
    n = int(c_custkey.numel())
    if n == 0:
        return revenue

    grid = (triton.cdiv(n, int(block_size)),)
    _K._q10_scatter_revenue_kernel[grid](
        c_custkey,
        l_extendedprice,
        l_discount,
        revenue,
        n,
        BLOCK_SIZE=int(block_size),
        num_warps=4,
    )
    return revenue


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
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               c_acctbal, n_name, c_address, c_phone, c_comment
        FROM customer, orders, lineitem, nation
        WHERE c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate >= CAST('1993-10-01' AS date)
          AND o_orderdate < CAST('1994-01-01' AS date)
          AND l_returnflag = 'R'
          AND c_nationkey = n_nationkey
        GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
        ORDER BY revenue DESC
        LIMIT 20;

    Description:
        TPC-H Q10 returned-item reporting. cuDF performs the selective date/returnflag
        filters and the order-lineitem join, which are well-supported relational steps.
        The hot aggregation path then runs on GPU in one fused Triton kernel: each joined
        row loads customer key, extended price, and discount, computes revenue in registers,
        and atomically accumulates into a dense customer-key revenue array. This avoids the
        reference's large customer join before aggregation, avoids materializing a per-row
        revenue column, and replaces PyTorch unique/inverse grouping with a single fused
        pass. After the top customer keys are found, cuDF joins only those few rows to
        customer and nation string/descriptive columns.

    Params:
        tables (dict[str, cudf.DataFrame]): input TPC-H tables keyed by table name.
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
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][
        ["o_orderkey", "o_custkey"]
    ]

    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    joined = lineitem_f.merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
        sort=False,
    )

    max_custkey = int(df_customer["c_custkey"].max())
    n_customer_slots = max_custkey + 1

    custkey_t = _to_torch(joined["o_custkey"], torch.int64)
    price_t = _to_torch(joined["l_extendedprice"], torch.float64)
    discount_t = _to_torch(joined["l_discount"], torch.float64)

    revenue_dense = _query_core(
        custkey_t,
        price_t,
        discount_t,
        n_customer_slots,
    )

    top_n_int = int(top_n)
    positive_groups = int(torch.count_nonzero(revenue_dense > 0.0).item())
    k = min(top_n_int, positive_groups)
    top_rev, top_idx = torch.topk(revenue_dense, k)
    top_keys = top_idx.to(torch.int64)

    agg_df = cudf.DataFrame(
        {
            "c_custkey": top_keys,
            "revenue": top_rev,
        }
    )

    cust_cols = df_customer[
        [
            "c_custkey",
            "c_name",
            "c_acctbal",
            "c_phone",
            "c_address",
            "c_comment",
            "c_nationkey",
        ]
    ]
    agg_df = agg_df.merge(cust_cols, on="c_custkey", how="inner", sort=False)

    agg_df = agg_df.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="c_nationkey",
        right_on="n_nationkey",
        how="inner",
        sort=False,
    )

    agg_df = agg_df.sort_values("revenue", ascending=False).head(top_n_int)

    result = cudf.DataFrame(
        {
            "c_custkey": agg_df["c_custkey"].reset_index(drop=True),
            "c_name": agg_df["c_name"].reset_index(drop=True),
            "revenue": agg_df["revenue"].reset_index(drop=True),
            "c_acctbal": agg_df["c_acctbal"].reset_index(drop=True),
            "n_name": agg_df["n_name"].reset_index(drop=True),
            "c_address": agg_df["c_address"].reset_index(drop=True),
            "c_phone": agg_df["c_phone"].reset_index(drop=True),
            "c_comment": agg_df["c_comment"].reset_index(drop=True),
        }
    )
    return result
