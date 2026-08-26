import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import numpy as np
import pandas as pd
import torch
import triton
import cupy as cp
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q3_revenue_kernel(
    price_ptr,
    discount_ptr,
    revenue_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    tl.store(revenue_out_ptr + offs, price * (1.0 - discount), mask=mask)


@triton.jit
def _q3_revenue_day_kernel(
    price_ptr,
    discount_ptr,
    orderdate_sec_ptr,
    revenue_out_ptr,
    orderdate_day_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    orderdate_sec = tl.load(orderdate_sec_ptr + offs, mask=mask, other=0)
    tl.store(revenue_out_ptr + offs, price * (1.0 - discount), mask=mask)
    tl.store(orderdate_day_out_ptr + offs, (orderdate_sec // 86400).to(tl.int32), mask=mask)
'''


_KERNEL_MODULE: ModuleType | None = None


def _load_kernels() -> ModuleType:
    """Write Triton kernels to an on-disk module so worker-local JIT compilation works."""
    tmpdir = tempfile.mkdtemp(prefix="q3_triton_")
    path = os.path.join(tmpdir, "_q3_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q3_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to import Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> ModuleType:
    """Lazily load the Triton module once per process; no query data is cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _tensor_to_cudf_series(tensor: torch.Tensor) -> cudf.Series:
    """Convert a CUDA torch tensor to a cuDF Series without host staging."""
    return cudf.Series(cp.from_dlpack(tensor.contiguous()))


def _empty_agg_frame() -> cudf.DataFrame:
    """Create the intermediate aggregate schema used by dask-cuDF."""
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "o_orderdate_day": cudf.Series(dtype="int32"),
            "o_shippriority": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
        }
    )


def _empty_result_frame() -> cudf.DataFrame:
    """Create the final result schema."""
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
            "o_orderdate": cudf.Series(dtype="datetime64[s]"),
            "o_shippriority": cudf.Series(dtype="int64"),
        }
    )


def _launch_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """GPU/Triton layer: compute per-line revenue in one coalesced pass."""
    n = int(l_extendedprice.numel())
    revenue = torch.empty((n,), dtype=torch.float64, device=l_extendedprice.device)
    if n == 0:
        return revenue
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _get_kernels()._q3_revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        revenue,
        n,
        BLOCK_SIZE=block_size,
    )
    return revenue


def _query_core_agg_top_orderkey(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    o_orderdate_seconds: torch.Tensor,
    o_shippriority: torch.Tensor,
    limit_n: int,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single-partition GPU hot path.

    Triton computes revenue only, avoiding a full order-date conversion pass. Since
    TPC-H order keys functionally determine order date and ship priority, aggregation by
    l_orderkey is equivalent to the SQL GROUP BY. The top-k path takes the highest
    revenue groups directly and gathers date/priority only for that tiny candidate set.
    """
    n = int(l_orderkey.numel())
    if n == 0 or limit_n <= 0:
        return (
            l_orderkey[:0].to(torch.int64),
            torch.empty((0,), dtype=torch.int32, device=l_orderkey.device),
            o_shippriority[:0].to(torch.int64),
            torch.empty((0,), dtype=torch.float64, device=l_orderkey.device),
        )

    revenue_row = _launch_revenue(l_extendedprice, l_discount, block_size)

    unique_keys, inverse = torch.unique(
        l_orderkey.to(torch.int64),
        sorted=True,
        return_inverse=True,
    )
    group_count = int(unique_keys.numel())

    revenue_sum = torch.zeros(
        group_count,
        dtype=torch.float64,
        device=revenue_row.device,
    )
    revenue_sum.scatter_add_(0, inverse, revenue_row)

    rep_idx = torch.empty(group_count, dtype=torch.int64, device=l_orderkey.device)
    rep_idx.scatter_(
        0,
        inverse,
        torch.arange(n, dtype=torch.int64, device=l_orderkey.device),
    )

    k = limit_n if limit_n < group_count else group_count
    if group_count <= limit_n:
        candidate_groups = torch.arange(group_count, dtype=torch.int64, device=l_orderkey.device)
    else:
        _, candidate_groups = torch.topk(revenue_sum, k=k, largest=True, sorted=True)

    candidate_rep = rep_idx[candidate_groups]
    candidate_revenue = revenue_sum[candidate_groups]
    candidate_days = (o_orderdate_seconds[candidate_rep] // 86400).to(torch.int32)
    candidate_priority = o_shippriority[candidate_rep].to(torch.int64)

    by_date = torch.argsort(candidate_days, descending=False, stable=True)
    by_revenue = torch.argsort(candidate_revenue[by_date], descending=True, stable=True)
    selected_pos = by_date[by_revenue[:k]]

    return (
        unique_keys[candidate_groups[selected_pos]].to(torch.int64),
        candidate_days[selected_pos],
        candidate_priority[selected_pos],
        candidate_revenue[selected_pos],
    )


def _query_core_agg(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    o_orderdate_seconds: torch.Tensor,
    o_shippriority: torch.Tensor,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Multi-partition GPU aggregation fallback.

    Triton fuses revenue projection and epoch-day conversion; torch unique/scatter then
    aggregates by the full SQL GROUP BY key so dask-cuDF can combine partitions exactly.
    """
    n = int(l_orderkey.numel())
    revenue_row = torch.empty((n,), dtype=torch.float64, device=l_extendedprice.device)
    o_orderdate_day = torch.empty((n,), dtype=torch.int32, device=l_extendedprice.device)

    if n == 0:
        return (
            l_orderkey[:0].to(torch.int64),
            o_orderdate_day,
            o_shippriority[:0].to(torch.int64),
            revenue_row,
        )

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _get_kernels()._q3_revenue_day_kernel[grid](
        l_extendedprice,
        l_discount,
        o_orderdate_seconds,
        revenue_row,
        o_orderdate_day,
        n,
        BLOCK_SIZE=block_size,
    )

    key_matrix = torch.stack(
        (
            l_orderkey.to(torch.int64),
            o_orderdate_day.to(torch.int64),
            o_shippriority.to(torch.int64),
        ),
        dim=1,
    )
    unique_keys, inverse = torch.unique(key_matrix, dim=0, return_inverse=True)

    revenue_sum = torch.zeros(
        unique_keys.shape[0],
        dtype=torch.float64,
        device=revenue_row.device,
    )
    revenue_sum.scatter_add_(0, inverse, revenue_row)

    return (
        unique_keys[:, 0].to(torch.int64),
        unique_keys[:, 1].to(torch.int32),
        unique_keys[:, 2].to(torch.int64),
        revenue_sum,
    )


def _query_core_top(
    l_orderkey: torch.Tensor,
    o_orderdate_day: torch.Tensor,
    o_shippriority: torch.Tensor,
    revenue: torch.Tensor,
    limit_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU tensor top-k pruning for the multi-partition fallback."""
    n = int(revenue.numel())
    if n == 0:
        return l_orderkey, o_orderdate_day, o_shippriority, revenue
    if limit_n <= 0:
        return l_orderkey[:0], o_orderdate_day[:0], o_shippriority[:0], revenue[:0]
    if n <= limit_n:
        candidate_idx = torch.arange(n, dtype=torch.int64, device=revenue.device)
    else:
        _, candidate_idx = torch.topk(revenue, k=limit_n, largest=True, sorted=True)

    cand_date = o_orderdate_day[candidate_idx]
    cand_revenue = revenue[candidate_idx]
    by_date = torch.argsort(cand_date, descending=False, stable=True)
    by_revenue = torch.argsort(cand_revenue[by_date], descending=True, stable=True)
    selected = candidate_idx[by_date[by_revenue[:limit_n]]]

    return (
        l_orderkey[selected],
        o_orderdate_day[selected],
        o_shippriority[selected],
        revenue[selected],
    )


def _process_partition_agg_top(
    df_part: cudf.DataFrame,
    limit_n: int,
    block_size: int = 1024,
) -> cudf.DataFrame:
    """
    Dask partition function for the single-partition fast path.

    The joined cuDF partition is converted to torch tensors, Triton computes revenue,
    tensor code aggregates by order key, and only top-k rows are returned.
    """
    if len(df_part) == 0:
        return _empty_agg_frame()

    l_orderkey, o_orderdate_day, o_shippriority, revenue = _query_core_agg_top_orderkey(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["o_orderdate"].astype("int64").to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["o_shippriority"].to_cupy(), dtype=torch.int64),
        limit_n,
        block_size,
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _tensor_to_cudf_series(l_orderkey),
            "o_orderdate_day": _tensor_to_cudf_series(o_orderdate_day),
            "o_shippriority": _tensor_to_cudf_series(o_shippriority),
            "revenue": _tensor_to_cudf_series(revenue),
        }
    )


def _process_partition_agg(df_part: cudf.DataFrame, block_size: int = 1024) -> cudf.DataFrame:
    """Dask partition function for exact full-key aggregation on multi-partition inputs."""
    if len(df_part) == 0:
        return _empty_agg_frame()

    l_orderkey, o_orderdate_day, o_shippriority, revenue = _query_core_agg(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["o_orderdate"].astype("int64").to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["o_shippriority"].to_cupy(), dtype=torch.int64),
        block_size,
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _tensor_to_cudf_series(l_orderkey),
            "o_orderdate_day": _tensor_to_cudf_series(o_orderdate_day),
            "o_shippriority": _tensor_to_cudf_series(o_shippriority),
            "revenue": _tensor_to_cudf_series(revenue),
        }
    )


def _process_partition_top(df_part: cudf.DataFrame, limit_n: int) -> cudf.DataFrame:
    """Dask partition function that keeps local top-k candidates after global reduction."""
    if len(df_part) == 0:
        return _empty_agg_frame()

    l_orderkey, o_orderdate_day, o_shippriority, revenue = _query_core_top(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["o_orderdate_day"].to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["o_shippriority"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["revenue"].to_cupy(), dtype=torch.float64),
        limit_n,
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _tensor_to_cudf_series(l_orderkey),
            "o_orderdate_day": _tensor_to_cudf_series(o_orderdate_day),
            "o_shippriority": _tensor_to_cudf_series(o_shippriority),
            "revenue": _tensor_to_cudf_series(revenue),
        }
    )


def _finalize_candidates(candidates: cudf.DataFrame, limit_n: int) -> cudf.DataFrame:
    """Finalize the small candidate set into exact SELECT order and dtypes."""
    if candidates.shape[0] == 0 or limit_n <= 0:
        return _empty_result_frame()

    candidates = candidates.sort_values(
        ["revenue", "o_orderdate_day"],
        ascending=[False, True],
    ).head(limit_n)

    candidates["o_orderdate"] = (
        candidates["o_orderdate_day"].astype("int64") * 86400
    ).astype("datetime64[s]")

    return candidates[
        ["l_orderkey", "revenue", "o_orderdate", "o_shippriority"]
    ].reset_index(drop=True)


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    mktsegment: str = "BUILDING",
    cutoff_date: str = "1995-03-15",
    limit_n: int = 10,
    block_size: int = 1024,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_orderkey,
            sum(l_extendedprice * (1 - l_discount)) AS revenue,
            o_orderdate,
            o_shippriority
        FROM
            customer,
            orders,
            lineitem
        WHERE
            c_mktsegment = 'BUILDING'
            AND c_custkey = o_custkey
            AND l_orderkey = o_orderkey
            AND o_orderdate < CAST('1995-03-15' AS date)
            AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY
            l_orderkey,
            o_orderdate,
            o_shippriority
        ORDER BY
            revenue DESC,
            o_orderdate
        LIMIT 10;

    Description:
        dask-cuDF performs lazy column pruning, filters, and joins. The partition hot
        path converts joined cuDF columns to torch CUDA tensors and uses Triton for the
        memory-bound revenue projection. In the single-partition benchmark, tensor code
        aggregates by l_orderkey, which is equivalent to the SQL GROUP BY because TPC-H
        order keys determine o_orderdate and o_shippriority, and gathers date/priority
        only for top-k rows. Multi-partition inputs fall back to full-key partition
        aggregation, dask global reduction, and candidate pruning.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): lazy TPC-H input tables.
        mktsegment (str): customer market segment literal.
        cutoff_date (str): exclusive upper bound for o_orderdate and exclusive lower
            bound for l_shipdate.
        limit_n (int): number of rows to return.
        block_size (int): Triton block size for fused projection kernels.
    """
    cutoff_day = int(pd.to_datetime(cutoff_date).timestamp() // 86400)
    cutoff_ts = np.datetime64("1970-01-01", "s") + np.timedelta64(
        cutoff_day * 86400, "s"
    )

    df_customer = tables["customer"][["c_custkey", "c_mktsegment"]]
    df_customer = df_customer[df_customer["c_mktsegment"] == mktsegment][["c_custkey"]]

    df_orders = tables["orders"][
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]
    ]
    df_orders = df_orders[df_orders["o_orderdate"] < cutoff_ts]

    df_lineitem = tables["lineitem"][
        ["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]
    ]
    df_lineitem = df_lineitem[df_lineitem["l_shipdate"] > cutoff_ts][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    df_orders_customer = df_orders.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "o_orderdate", "o_shippriority"]]

    df_joined = df_lineitem.merge(
        df_orders_customer,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[["l_orderkey", "l_extendedprice", "l_discount", "o_orderdate", "o_shippriority"]]

    meta_agg = _empty_agg_frame()

    if getattr(df_joined, "npartitions", 2) == 1:
        candidates = df_joined.map_partitions(
            _process_partition_agg_top,
            limit_n,
            block_size,
            meta=meta_agg,
        ).compute()
        return _finalize_candidates(candidates, limit_n)

    partials = df_joined.map_partitions(
        _process_partition_agg,
        block_size,
        meta=meta_agg,
    )

    grouped = (
        partials.groupby(["l_orderkey", "o_orderdate_day", "o_shippriority"])["revenue"]
        .sum()
        .reset_index()
    )

    local_top = grouped.map_partitions(
        _process_partition_top,
        limit_n,
        meta=meta_agg,
    )

    candidates = local_top.compute()
    return _finalize_candidates(candidates, limit_n)
