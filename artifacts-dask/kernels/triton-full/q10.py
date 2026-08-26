from __future__ import annotations

import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _revenue_kernel(
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    revenue = price * (1.0 - discount)

    tl.store(out_ptr + offs, revenue, mask=mask)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q10_triton_")
    path = os.path.join(tmpdir, "_q10_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q10_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_KERNEL_MODULE: Any | None = None


def _get_kernels() -> Any:
    """Lazy-load the on-disk Triton module on each worker; no query data is cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _empty_partial() -> cudf.DataFrame:
    """Create an empty partition-local revenue-by-customer frame with stable dtypes."""
    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series([], dtype="int64"),
            "revenue": cudf.Series([], dtype="float64"),
        }
    )


def _empty_result() -> cudf.DataFrame:
    """Create an empty final result frame matching the SQL projection and dtypes."""
    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series([], dtype="int64"),
            "c_name": cudf.Series([], dtype="object"),
            "revenue": cudf.Series([], dtype="float64"),
            "c_acctbal": cudf.Series([], dtype="float64"),
            "n_name": cudf.Series([], dtype="object"),
            "c_address": cudf.Series([], dtype="object"),
            "c_phone": cudf.Series([], dtype="object"),
            "c_comment": cudf.Series([], dtype="object"),
        }
    )


def _launch_revenue_kernel(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU tensor layer: launch one Triton elementwise pass computing
    l_extendedprice * (1 - l_discount). This replaces separate PyTorch eager
    arithmetic and keeps the projection as a single coalesced HBM pass.
    """
    n = int(l_extendedprice.numel())
    out = torch.empty((n,), dtype=torch.float64, device=l_extendedprice.device)
    if n == 0:
        return out

    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        out,
        n,
        BLOCK_SIZE=block_size,
    )
    return out


def _query_core_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> torch.Tensor:
    """
    Pure tensor core for the partition hot path.

    Runs on GPU tensors and calls a fused Triton kernel to compute revenue in
    float64. The following variable-cardinality customer aggregation is left to
    cuDF groupby, which is the appropriate primitive for unbounded keys.
    """
    return _launch_revenue_kernel(l_extendedprice, l_discount)


def _process_partition_customer_revenue(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF layer for joined order-lineitem rows.

    Input is one eager cuDF partition containing o_custkey, l_extendedprice, and
    l_discount after dask-cuDF has performed the date/returnflag filters and the
    order-lineitem join. The projection l_extendedprice * (1 - l_discount) runs
    in one Triton GPU pass; cuDF then performs a partition-local groupby by
    c_custkey. Grouping by only the customer key is valid for TPC-H because the
    remaining selected customer/nation columns are functionally determined by
    c_custkey, and it avoids carrying/grouping large string columns through the
    fact-table hot path.
    """
    n = len(df_part)
    if n == 0:
        return _empty_partial()

    custkey = torch.as_tensor(df_part["o_custkey"].to_cupy(), dtype=torch.int64)
    price = torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount = torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64)

    revenue = _query_core_revenue(price, discount)

    df_out = cudf.DataFrame(
        {
            "c_custkey": cudf.Series(custkey),
            "revenue": cudf.Series(revenue),
        }
    )
    return df_out.groupby(
        ["c_custkey"],
        dropna=False,
        as_index=False,
    ).agg({"revenue": "sum"})


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1993-10-01",
    end_date: str = "1994-01-01",
    returnflag: str = "R",
    result_limit: int = 20,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_custkey,
            c_name,
            sum(l_extendedprice * (1 - l_discount)) AS revenue,
            c_acctbal,
            n_name,
            c_address,
            c_phone,
            c_comment
        FROM
            customer,
            orders,
            lineitem,
            nation
        WHERE
            c_custkey = o_custkey
            AND l_orderkey = o_orderkey
            AND o_orderdate >= CAST('1993-10-01' AS date)
            AND o_orderdate < CAST('1994-01-01' AS date)
            AND l_returnflag = 'R'
            AND c_nationkey = n_nationkey
        GROUP BY
            c_custkey,
            c_name,
            c_acctbal,
            c_phone,
            n_name,
            c_address,
            c_comment
        ORDER BY
            revenue DESC
        LIMIT 20;

    Description:
        Implements the TPC-H Q10 returned-customer revenue query with a reduced
        hot path. dask-cuDF lazily filters orders by date, filters lineitem by
        returnflag, prunes columns, and joins orders to lineitem. Each joined
        partition is processed by `_process_partition_customer_revenue`: cuDF
        exposes columns as GPU tensors, a Triton kernel computes the revenue
        projection in one coalesced pass, and cuDF performs a partition-local
        groupby by customer key. dask-cuDF then globally reduces those partial
        customer revenues. Only the top revenue customer keys are materialized
        before scanning customer/nation dimensions for the final projected
        string columns. This is faster than the reference because it avoids
        joining and grouping large fact rows with customer string columns, uses
        one fused Triton projection instead of eager PyTorch temporaries, and
        postpones dimension lookups until after top-k revenue selection.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): Lazy TPC-H input tables.
        start_date (str): Inclusive lower bound for o_orderdate.
        end_date (str): Exclusive upper bound for o_orderdate.
        returnflag (str): Required l_returnflag value.
        result_limit (int): Number of rows to return after revenue-desc ordering.
    """
    output_cols = [
        "c_custkey",
        "c_name",
        "revenue",
        "c_acctbal",
        "n_name",
        "c_address",
        "c_phone",
        "c_comment",
    ]

    if result_limit <= 0:
        return _empty_result()

    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)

    df_orders_src = tables["orders"][["o_orderkey", "o_custkey", "o_orderdate"]]
    df_orders = df_orders_src[
        (df_orders_src["o_orderdate"] >= start_ts)
        & (df_orders_src["o_orderdate"] < end_ts)
    ][["o_orderkey", "o_custkey"]]
    df_orders = df_orders.assign(
        o_orderkey=df_orders["o_orderkey"].astype("int64"),
        o_custkey=df_orders["o_custkey"].astype("int64"),
    )

    df_lineitem = tables["lineitem"]
    df_lineitem = df_lineitem[df_lineitem["l_returnflag"] == returnflag][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]
    df_lineitem = df_lineitem.assign(
        l_orderkey=df_lineitem["l_orderkey"].astype("int64")
    )

    df_order_lineitem = df_orders.merge(
        df_lineitem,
        left_on="o_orderkey",
        right_on="l_orderkey",
    )[["o_custkey", "l_extendedprice", "l_discount"]]

    meta_partial = _empty_partial()
    partials = df_order_lineitem.map_partitions(
        _process_partition_customer_revenue,
        meta=meta_partial,
    )

    revenue_by_cust_ddf = partials.groupby("c_custkey")["revenue"].sum().reset_index()
    revenue_by_cust = revenue_by_cust_ddf.compute()

    if len(revenue_by_cust) == 0:
        return _empty_result()

    top_revenue = (
        revenue_by_cust.sort_values("revenue", ascending=False)
        .head(result_limit)
        .reset_index(drop=True)
    )

    if len(top_revenue) == 0:
        return _empty_result()

    top_keys = [int(x) for x in top_revenue["c_custkey"].to_pandas().tolist()]

    df_customer = tables["customer"][
        [
            "c_custkey",
            "c_name",
            "c_acctbal",
            "c_nationkey",
            "c_address",
            "c_phone",
            "c_comment",
        ]
    ]
    df_customer = df_customer.assign(
        c_custkey=df_customer["c_custkey"].astype("int64"),
        c_nationkey=df_customer["c_nationkey"].astype("int64"),
    )
    df_customer_top = df_customer[df_customer["c_custkey"].isin(top_keys)]
    customer_top = df_customer_top.compute()

    df_nation = tables["nation"][["n_nationkey", "n_name"]]
    df_nation = df_nation.assign(
        n_nationkey=df_nation["n_nationkey"].astype("int64")
    )
    nation = df_nation.compute()

    result = top_revenue.merge(
        customer_top,
        on="c_custkey",
        how="inner",
    )
    result = result.merge(
        nation,
        left_on="c_nationkey",
        right_on="n_nationkey",
        how="inner",
    )

    result = result[output_cols]
    result = (
        result.sort_values("revenue", ascending=False)
        .head(result_limit)
        .reset_index(drop=True)
    )
    return result
