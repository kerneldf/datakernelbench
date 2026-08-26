import torch
import cudf
import dask_cudf
import pandas as pd
import cupy as cp


def _torch_to_cudf_series(values: torch.Tensor) -> cudf.Series:
    values_contig = values.detach().contiguous()
    return cudf.Series(cp.from_dlpack(values_contig))


def _query_core_agg(
    l_orderkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    o_orderdate_day: torch.Tensor,
    o_shippriority: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    revenue = l_extendedprice * (1.0 - l_discount)

    key_matrix = torch.stack(
        [
            l_orderkey.to(torch.int64),
            o_orderdate_day.to(torch.int64),
            o_shippriority.to(torch.int64),
        ],
        dim=1,
    )

    keys, inverse = torch.unique(key_matrix, dim=0, return_inverse=True)

    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=revenue.device)
    sums.scatter_add_(0, inverse, revenue.to(torch.float64))

    return (
        keys[:, 0].to(torch.int64),
        keys[:, 1].to(torch.int32),
        keys[:, 2].to(torch.int32),
        sums,
    )


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    o_orderdate_day = (df_part["o_orderdate"].astype("int64") // 86400).astype("int32")

    out_orderkey, out_orderdate_day, out_shippriority, out_revenue = _query_core_agg(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(o_orderdate_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["o_shippriority"].to_cupy(), dtype=torch.int32),
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _torch_to_cudf_series(out_orderkey),
            "o_orderdate_day": _torch_to_cudf_series(out_orderdate_day),
            "o_shippriority": _torch_to_cudf_series(out_shippriority),
            "revenue": _torch_to_cudf_series(out_revenue),
        }
    )


def _query_core_top(
    l_orderkey: torch.Tensor,
    revenue: torch.Tensor,
    o_orderdate_day: torch.Tensor,
    o_shippriority: torch.Tensor,
    result_limit: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(revenue.shape[0])
    if n == 0 or result_limit <= 0:
        empty_idx = torch.empty(0, dtype=torch.int64, device=revenue.device)
        return (
            l_orderkey[empty_idx],
            revenue[empty_idx],
            o_orderdate_day[empty_idx],
            o_shippriority[empty_idx],
        )

    k = min(result_limit, n)

    idx_by_date = torch.argsort(o_orderdate_day, descending=False, stable=True)
    revenue_by_date = revenue[idx_by_date]
    idx_by_revenue_local = torch.argsort(revenue_by_date, descending=True, stable=True)
    top_idx = idx_by_date[idx_by_revenue_local[:k]]

    return (
        l_orderkey[top_idx],
        revenue[top_idx],
        o_orderdate_day[top_idx],
        o_shippriority[top_idx],
    )


def _process_partition_top(df_part: cudf.DataFrame, result_limit: int) -> cudf.DataFrame:
    out_orderkey, out_revenue, out_orderdate_day, out_shippriority = _query_core_top(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["revenue"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["o_orderdate_day"].to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["o_shippriority"].to_cupy(), dtype=torch.int32),
        result_limit,
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _torch_to_cudf_series(out_orderkey),
            "revenue": _torch_to_cudf_series(out_revenue),
            "o_orderdate_day": _torch_to_cudf_series(out_orderdate_day),
            "o_shippriority": _torch_to_cudf_series(out_shippriority),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    mktsegment: str = "BUILDING",
    cutoff_date: str = "1995-03-15",
    result_limit: int = 10,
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
        Filters customer, orders, and lineitem lazily with dask-cuDF, performs the
        required joins lazily, computes partition-local Torch revenue aggregates, uses
        dask-cuDF for the global grouped sum, then applies a Torch local top-k stage and
        materializes only the small candidate set for final ordering and LIMIT.

    Params:
        tables: Dictionary containing dask-cuDF DataFrames "customer", "orders", and
            "lineitem".
        mktsegment: Customer market segment literal.
        cutoff_date: Date literal for o_orderdate < cutoff and l_shipdate > cutoff.
        result_limit: LIMIT value.
    """
    empty_out = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
            "o_orderdate": cudf.Series(dtype="datetime64[s]"),
            "o_shippriority": cudf.Series(dtype="int32"),
        }
    )

    if result_limit <= 0:
        return empty_out

    cutoff_day = int(pd.to_datetime(cutoff_date).timestamp() // 86400)
    cutoff_ts = pd.to_datetime(cutoff_day, unit="D", origin="unix")

    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    df_customer_filtered = df_customer[df_customer["c_mktsegment"] == mktsegment][
        ["c_custkey"]
    ]

    df_orders_filtered = df_orders[df_orders["o_orderdate"] < cutoff_ts][
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]
    ]

    df_orders_customer = df_orders_filtered.merge(
        df_customer_filtered,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "o_orderdate", "o_shippriority"]]

    df_lineitem_filtered = df_lineitem[df_lineitem["l_shipdate"] > cutoff_ts][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    joined = df_lineitem_filtered.merge(
        df_orders_customer,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[["l_orderkey", "l_extendedprice", "l_discount", "o_orderdate", "o_shippriority"]]

    meta_agg = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "o_orderdate_day": cudf.Series(dtype="int32"),
            "o_shippriority": cudf.Series(dtype="int32"),
            "revenue": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        meta=meta_agg,
    )

    reduced = (
        partials.groupby(["l_orderkey", "o_orderdate_day", "o_shippriority"])
        .agg({"revenue": "sum"})
        .reset_index()
    )

    meta_top = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
            "o_orderdate_day": cudf.Series(dtype="int32"),
            "o_shippriority": cudf.Series(dtype="int32"),
        }
    )

    local_tops = reduced.map_partitions(
        _process_partition_top,
        result_limit,
        meta=meta_top,
    )

    candidates = local_tops.compute()

    if candidates.shape[0] == 0:
        return empty_out

    candidates = candidates.sort_values(
        ["revenue", "o_orderdate_day"],
        ascending=[False, True],
    ).head(result_limit)

    candidates["o_orderdate"] = cudf.to_datetime(
        candidates["o_orderdate_day"].astype("int64") * 86400,
        unit="s",
    ).astype("datetime64[s]")

    return candidates[
        ["l_orderkey", "revenue", "o_orderdate", "o_shippriority"]
    ].reset_index(drop=True)
