import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import cupy as cp
import torch
import triton
import cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q10_mark_valid_customers_kernel(
    customer_key_ptr,
    valid_ptr,
    n_customers,
    table_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    raw_key = tl.load(customer_key_ptr + offs, mask=mask, other=-1)
    in_range = mask & (raw_key >= 0) & (raw_key < table_size)
    key = tl.where(in_range, raw_key, 0)
    tl.store(valid_ptr + key, 1, mask=in_range)


@triton.jit
def _q10_dense_revenue_kernel(
    custkey_ptr,
    price_ptr,
    discount_ptr,
    valid_ptr,
    revenue_ptr,
    count_ptr,
    n_rows,
    table_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_rows

    raw_key = tl.load(custkey_ptr + offs, mask=row_mask, other=-1)
    in_range = row_mask & (raw_key >= 0) & (raw_key < table_size)
    key = tl.where(in_range, raw_key, 0)

    exists = tl.load(valid_ptr + key, mask=in_range, other=0) != 0
    keep = in_range & exists

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    revenue = price * (1.0 - discount)

    safe_key = tl.where(keep, key, 0)
    tl.atomic_add(revenue_ptr + safe_key, tl.where(keep, revenue, 0.0), sem="relaxed", mask=keep)
    one = tl.full((BLOCK_SIZE,), 1, tl.int32)
    tl.atomic_add(count_ptr + safe_key, one, sem="relaxed", mask=keep)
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
        raise ImportError("failed to create import spec for Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _torch_to_cudf_series(tensor: torch.Tensor) -> cudf.Series:
    """Convert a GPU torch tensor to a cuDF Series through DLPack without a host copy."""
    arr = cp.from_dlpack(tensor.detach().contiguous())
    return cudf.Series(arr)


def _empty_result(df_customer: cudf.DataFrame, df_nation: cudf.DataFrame) -> cudf.DataFrame:
    """Build an empty cuDF result with the required SQL projection order and dtypes."""
    c0 = df_customer.head(0)
    n0 = df_nation.head(0)
    return cudf.DataFrame(
        {
            "c_custkey": c0["c_custkey"].reset_index(drop=True),
            "c_name": c0["c_name"].reset_index(drop=True),
            "revenue": cudf.Series([], dtype="float64"),
            "c_acctbal": c0["c_acctbal"].reset_index(drop=True),
            "n_name": n0["n_name"].reset_index(drop=True),
            "c_address": c0["c_address"].reset_index(drop=True),
            "c_phone": c0["c_phone"].reset_index(drop=True),
            "c_comment": c0["c_comment"].reset_index(drop=True),
        }
    )


def _launch_mark_valid_customers(
    customer_keys: torch.Tensor,
    valid: torch.Tensor,
    table_size: int,
    block_size: int = 1024,
) -> None:
    """
    GPU/Triton: mark customer keys in a dense validity bitmap.

    This small dimension-table pass lets the later fused aggregate exactly mimic the
    customer inner join while avoiding a large string-bearing customer join before
    aggregation.
    """
    n_customers = int(customer_keys.numel())
    if n_customers == 0:
        return
    grid = (triton.cdiv(n_customers, block_size),)
    _K._q10_mark_valid_customers_kernel[grid](
        customer_keys,
        valid,
        n_customers,
        table_size,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )


def _launch_dense_revenue_aggregate(
    custkeys: torch.Tensor,
    prices: torch.Tensor,
    discounts: torch.Tensor,
    valid: torch.Tensor,
    table_size: int,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/Triton: one fused pass over joined lineitem/order rows.

    The kernel loads customer key, extended price, and discount once, checks the
    customer-valid bitmap in registers, computes l_extendedprice*(1-l_discount),
    and atomically accumulates fp64 revenue into a dense per-customer array. This
    replaces PyTorch's materialized revenue vector plus unique/scatter path with
    fewer temporaries and a coalesced memory-bound scan.
    """
    device = prices.device
    revenue = torch.zeros(table_size, dtype=torch.float64, device=device)
    counts = torch.zeros(table_size, dtype=torch.int32, device=device)

    n_rows = int(prices.numel())
    if n_rows == 0:
        return revenue, counts

    grid = (triton.cdiv(n_rows, block_size),)
    _K._q10_dense_revenue_kernel[grid](
        custkeys,
        prices,
        discounts,
        valid,
        revenue,
        counts,
        n_rows,
        table_size,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return revenue, counts


def _query_core(
    c_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    customer_keys: torch.Tensor,
    max_custkey: int,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/Triton core for Q10 revenue aggregation.

    Runs dimension-key bitmap creation and the large revenue aggregation on GPU.
    The dense atomic aggregation is faster for TPC-H customer keys because it
    avoids sorting/unique over the large joined fact stream; only the compact
    active customer set is handed back for top-k and cuDF string/dimension joins.
    """
    if int(top_n) < 0:
        raise ValueError("top_n must be non-negative")
    device = l_extendedprice.device
    if int(top_n) == 0 or int(c_custkey.numel()) == 0 or max_custkey < 0:
        return (
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
        )

    table_size = int(max_custkey) + 1
    valid = torch.zeros(table_size, dtype=torch.uint8, device=device)
    _launch_mark_valid_customers(customer_keys, valid, table_size)

    revenue, counts = _launch_dense_revenue_aggregate(
        c_custkey,
        l_extendedprice,
        l_discount,
        valid,
        table_size,
    )

    active_keys = torch.nonzero(counts, as_tuple=False).flatten()
    if int(active_keys.numel()) == 0:
        return (
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
        )

    active_revenue = revenue[active_keys]
    k = min(int(top_n), int(active_revenue.numel()))
    top_revenue, top_pos = torch.topk(active_revenue, k)
    top_keys = active_keys[top_pos].to(torch.int64)
    return top_keys, top_revenue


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
          AND o_orderdate >= DATE '1993-10-01'
          AND o_orderdate <  DATE '1994-01-01'
          AND l_returnflag = 'R'
          AND c_nationkey = n_nationkey
        GROUP BY c_custkey, c_name, c_acctbal, c_phone,
                 n_name, c_address, c_comment
        ORDER BY revenue DESC
        LIMIT 20;

    Description:
        TPC-H Q10 returned item reporting. cuDF performs the relational filters,
        integer date conversion, fact-table join, and final string/dimension
        projections. The hot revenue aggregation runs in Triton: a customer
        validity bitmap is built on GPU, then a single fused memory-bound pass
        computes l_extendedprice*(1-l_discount) and atomically accumulates fp64
        revenue by dense customer key. This avoids the reference PyTorch
        revenue temporary plus unique/scatter aggregation and keeps the large
        joined fact stream on the GPU.

    Params:
        tables: Mapping containing cuDF DataFrames customer, orders, lineitem,
            and nation.
        orderdate_lo: Inclusive lower bound for o_orderdate.
        orderdate_hi: Exclusive upper bound for o_orderdate.
        returnflag_val: Required l_returnflag value.
        top_n: Number of highest-revenue customers to return.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_nation = tables["nation"]

    top_n_int = int(top_n)
    if top_n_int <= 0 or len(df_customer) == 0:
        return _empty_result(df_customer, df_nation)

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days < hi_days)][
        ["o_orderkey", "o_custkey"]
    ]

    if len(orders_f) == 0:
        return _empty_result(df_customer, df_nation)

    lineitem_f = df_lineitem[df_lineitem["l_returnflag"] == returnflag_val][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    if len(lineitem_f) == 0:
        return _empty_result(df_customer, df_nation)

    joined = lineitem_f.merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )

    if len(joined) == 0:
        return _empty_result(df_customer, df_nation)

    max_custkey_any: Any = df_customer["c_custkey"].max()
    max_custkey = int(max_custkey_any)

    joined_custkey_t = torch.as_tensor(joined["o_custkey"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    customer_key_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)

    top_keys_t, top_revenue_t = _query_core(
        joined_custkey_t,
        price_t,
        discount_t,
        customer_key_t,
        max_custkey,
        top_n_int,
    )

    if int(top_keys_t.numel()) == 0:
        return _empty_result(df_customer, df_nation)

    torch.cuda.current_stream(device=top_revenue_t.device).synchronize()

    agg_df = cudf.DataFrame(
        {
            "c_custkey": _torch_to_cudf_series(top_keys_t),
            "revenue": _torch_to_cudf_series(top_revenue_t),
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
    agg_df = agg_df.merge(cust_cols, on="c_custkey")
    agg_df = agg_df.merge(
        df_nation[["n_nationkey", "n_name"]],
        left_on="c_nationkey",
        right_on="n_nationkey",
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
