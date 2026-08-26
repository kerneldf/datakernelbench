import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _mark_candidates_kernel(
    cand_orderkey_ptr,
    flag_ptr,
    n_candidates,
    dense_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_candidates
    ok = tl.load(cand_orderkey_ptr + offs, mask=mask, other=0)
    valid = mask & (ok >= 0) & (ok < dense_size)
    safe_ok = tl.where(valid, ok, 0)
    tl.store(flag_ptr + safe_ok, valid, mask=mask)


@triton.jit
def _lineitem_candidate_revenue_kernel(
    l_orderkey_ptr,
    l_shipdate_days_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    cand_flag_ptr,
    revenue_by_order_ptr,
    count_by_order_ptr,
    n_lineitem,
    dense_size,
    shipdate_lo_days,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_lineitem

    shipdate = tl.load(l_shipdate_days_ptr + offs, mask=mask, other=shipdate_lo_days)
    ok = tl.load(l_orderkey_ptr + offs, mask=mask, other=0)

    date_keep = mask & (shipdate > shipdate_lo_days)
    key_valid = date_keep & (ok >= 0) & (ok < dense_size)
    safe_ok = tl.where(key_valid, ok, 0)

    is_candidate = tl.load(cand_flag_ptr + safe_ok, mask=key_valid, other=0)
    keep = key_valid & is_candidate

    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    rev = price * (1.0 - discount)

    tl.atomic_add(revenue_by_order_ptr + safe_ok, rev, sem="relaxed", mask=keep)
    one = tl.full((BLOCK_SIZE,), 1, tl.int32)
    tl.atomic_add(count_by_order_ptr + safe_ok, one, sem="relaxed", mask=keep)


@triton.jit
def _gather_candidate_revenue_kernel(
    cand_orderkey_ptr,
    revenue_by_order_ptr,
    count_by_order_ptr,
    out_revenue_ptr,
    out_keep_ptr,
    n_candidates,
    dense_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_candidates

    ok = tl.load(cand_orderkey_ptr + offs, mask=mask, other=0)
    valid = mask & (ok >= 0) & (ok < dense_size)
    safe_ok = tl.where(valid, ok, 0)

    rev = tl.load(revenue_by_order_ptr + safe_ok, mask=valid, other=0.0)
    cnt = tl.load(count_by_order_ptr + safe_ok, mask=valid, other=0)
    keep = valid & (cnt > 0)

    tl.store(out_revenue_ptr + offs, rev, mask=mask)
    tl.store(out_keep_ptr + offs, keep, mask=mask)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q3_triton_")
    path = os.path.join(tmpdir, "_q3_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q3_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton Q3 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result() -> cudf.DataFrame:
    """Create an empty cuDF result with the exact SQL output schema and dtypes."""
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series([], dtype="int64"),
            "revenue": cudf.Series([], dtype="float64"),
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": cudf.Series([], dtype="int32"),
        }
    )


def _build_dense_candidate_revenue(
    df_lineitem: cudf.DataFrame,
    cand_orderkeys: torch.Tensor,
    dense_size: int,
    shipdate_lo_days: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/Triton path: build a dense candidate flag table, then scan lineitem once.

    The lineitem scan is memory-bound. The Triton kernel fuses shipdate filtering,
    dense semi-join probing, conditional price/discount loads, revenue projection,
    and per-order atomic aggregation. This avoids materializing the large
    customer-orders-lineitem join and avoids a variable-key groupby over lineitem.
    """
    device = cand_orderkeys.device
    cand_flag = torch.zeros(dense_size, dtype=torch.bool, device=device)
    revenue_by_order = torch.zeros(dense_size, dtype=torch.float64, device=device)
    count_by_order = torch.zeros(dense_size, dtype=torch.int32, device=device)

    n_candidates = int(cand_orderkeys.numel())
    if n_candidates > 0:
        grid_mark = (triton.cdiv(n_candidates, block_size),)
        _K._mark_candidates_kernel[grid_mark](
            cand_orderkeys,
            cand_flag,
            n_candidates,
            dense_size,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )

    l_shipdate_days = (
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    )
    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_shipdate_days_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    l_extendedprice_t = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)

    n_lineitem = int(l_orderkey_t.numel())
    if n_lineitem > 0:
        grid_scan = (triton.cdiv(n_lineitem, block_size),)
        _K._lineitem_candidate_revenue_kernel[grid_scan](
            l_orderkey_t,
            l_shipdate_days_t,
            l_extendedprice_t,
            l_discount_t,
            cand_flag,
            revenue_by_order,
            count_by_order,
            n_lineitem,
            dense_size,
            shipdate_lo_days,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )

    return revenue_by_order, count_by_order


def _gather_candidate_revenue(
    cand_orderkeys: torch.Tensor,
    revenue_by_order: torch.Tensor,
    count_by_order: torch.Tensor,
    dense_size: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/Triton path: gather aggregated revenue for order candidates.

    The kernel emits both revenue and a boolean existence mask based on a qualifying
    lineitem count, so zero-revenue orders remain semantically correct if they have
    at least one qualifying lineitem.
    """
    n_candidates = int(cand_orderkeys.numel())
    out_revenue = torch.empty(n_candidates, dtype=torch.float64, device=cand_orderkeys.device)
    out_keep = torch.empty(n_candidates, dtype=torch.bool, device=cand_orderkeys.device)
    if n_candidates == 0:
        return out_revenue, out_keep

    grid = (triton.cdiv(n_candidates, block_size),)
    _K._gather_candidate_revenue_kernel[grid](
        cand_orderkeys,
        revenue_by_order,
        count_by_order,
        out_revenue,
        out_keep,
        n_candidates,
        dense_size,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return out_revenue, out_keep


def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
    block_size: int = 1024,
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

    Description:
        TPC-H Q3 - Shipping Priority. cuDF handles the string filter and the
        customer-orders join, producing the relatively small set of candidate
        orders with o_orderdate below the bound. Triton then runs the hot
        memory-bound lineitem path: it marks candidate orderkeys in a dense GPU
        table and performs one fused lineitem scan for shipdate filtering,
        candidate probing, conditional price/discount loading, revenue projection,
        and per-order aggregation. This avoids materializing the large joined
        lineitem table and avoids the reference Torch multi-column unique/scatter
        aggregation. cuDF performs only the final small filter/sort/top-N assembly.

    Params:
        tables (dict[str, cudf.DataFrame]): input TPC-H tables keyed by table name.
        mktsegment (str): customer market segment filter.
        orderdate_hi (str): exclusive upper bound on o_orderdate.
        shipdate_lo (str): exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
        block_size (int): Triton block size for dense marking, scan, and gather.
    """
    if int(top_n) <= 0:
        return _empty_result()

    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    o_orderdate_days = (
        (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    )
    orders_slim = cudf.DataFrame(
        {
            "o_orderkey": df_orders["o_orderkey"],
            "o_custkey": df_orders["o_custkey"],
            "o_orderdate_days": o_orderdate_days,
            "o_shippriority": df_orders["o_shippriority"],
        }
    )
    orders_f = orders_slim[orders_slim["o_orderdate_days"] < orderdate_hi_days]

    candidates = orders_f.merge(
        cust_f, left_on="o_custkey", right_on="c_custkey", how="inner"
    )[["o_orderkey", "o_orderdate_days", "o_shippriority"]].reset_index(drop=True)

    n_candidates = len(candidates)
    if n_candidates == 0:
        return _empty_result()

    dense_size = int(candidates["o_orderkey"].max()) + 1
    cand_orderkeys_t = torch.as_tensor(
        candidates["o_orderkey"].to_cupy(), dtype=torch.int64
    )

    revenue_by_order, count_by_order = _build_dense_candidate_revenue(
        df_lineitem=df_lineitem,
        cand_orderkeys=cand_orderkeys_t,
        dense_size=dense_size,
        shipdate_lo_days=shipdate_lo_days,
        block_size=int(block_size),
    )

    cand_revenue_t, cand_keep_t = _gather_candidate_revenue(
        cand_orderkeys=cand_orderkeys_t,
        revenue_by_order=revenue_by_order,
        count_by_order=count_by_order,
        dense_size=dense_size,
        block_size=int(block_size),
    )

    candidates = candidates.reset_index(drop=True)
    candidates["revenue"] = cudf.Series(cand_revenue_t)
    filtered = candidates[cudf.Series(cand_keep_t)]

    if len(filtered) == 0:
        return _empty_result()

    top = filtered.sort_values(
        by=["revenue", "o_orderdate_days", "o_orderkey"],
        ascending=[False, True, True],
    ).head(int(top_n))

    out = cudf.DataFrame()
    out["l_orderkey"] = top["o_orderkey"].astype("int64")
    out["revenue"] = top["revenue"].astype("float64")
    out["o_orderdate"] = (top["o_orderdate_days"].astype("int64") * 86400).astype(
        "datetime64[s]"
    )
    out["o_shippriority"] = top["o_shippriority"].astype("int32")
    return out.reset_index(drop=True)
