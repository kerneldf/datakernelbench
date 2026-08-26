import torch
import cudf
import dask_cudf
import pandas as pd


def _query_core(
    s_nationkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys, inverse = torch.unique(s_nationkey, return_inverse=True)

    revenue = l_extendedprice * (1.0 - l_discount)
    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=revenue.device)
    sums.scatter_add_(0, inverse, revenue)

    return keys, sums


def _process_partition(df_part: cudf.DataFrame) -> cudf.DataFrame:
    nation_keys, revenues = _query_core(
        torch.as_tensor(df_part["s_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
    )

    return cudf.DataFrame(
        {
            "s_nationkey": cudf.Series(nation_keys),
            "revenue": cudf.Series(revenues),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    region_name: str = "ASIA",
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            n_name,
            sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM
            customer,
            orders,
            lineitem,
            supplier,
            nation,
            region
        WHERE
            c_custkey = o_custkey
            AND l_orderkey = o_orderkey
            AND l_suppkey = s_suppkey
            AND c_nationkey = s_nationkey
            AND s_nationkey = n_nationkey
            AND n_regionkey = r_regionkey
            AND r_name = 'ASIA'
            AND o_orderdate >= CAST('1994-01-01' AS date)
            AND o_orderdate < CAST('1995-01-01' AS date)
        GROUP BY
            n_name
        ORDER BY
            revenue DESC;

    Description:
        Implements TPC-H Q5-style revenue by nation. The region/nation, customer,
        supplier, orders, and lineitem joins are performed lazily with dask-cudf.
        The final joined rows are reduced per partition with Torch by grouping on
        supplier nation key and summing l_extendedprice * (1 - l_discount).
        Dask-cudf performs the global reduction over the small partial aggregate,
        then the result is joined to nation names and sorted by revenue descending.

    Params:
        region_name (str): region filter literal, default 'ASIA'.
        start_date (str): inclusive order date lower bound, default '1994-01-01'.
        end_date (str): exclusive order date upper bound, default '1995-01-01'.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    df_region = tables["region"]
    df_nation = tables["nation"]
    df_supplier = tables["supplier"]
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Small dimension restriction: nations in the requested region.
    df_region_filtered = df_region[df_region["r_name"] == region_name][["r_regionkey"]]

    df_nation_region = df_nation[["n_nationkey", "n_name", "n_regionkey"]].merge(
        df_region_filtered,
        left_on="n_regionkey",
        right_on="r_regionkey",
    )[["n_nationkey", "n_name"]]

    df_nation_keys = df_nation_region[["n_nationkey"]]

    # Restrict suppliers and customers to nations in the selected region.
    df_supplier_region = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        df_nation_keys,
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[["s_suppkey", "s_nationkey"]]

    df_customer_region = df_customer[["c_custkey", "c_nationkey"]].merge(
        df_nation_keys,
        left_on="c_nationkey",
        right_on="n_nationkey",
    )[["c_custkey", "c_nationkey"]]

    # Normalize order dates to int32 day counts and apply the date range lazily.
    order_day = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    df_orders_filtered = df_orders[
        (order_day >= start_day) & (order_day < end_day)
    ][["o_orderkey", "o_custkey"]]

    # Orders joined to customers carry the customer nation.
    df_orders_customer = df_orders_filtered.merge(
        df_customer_region,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "c_nationkey"]]

    # Join lineitem to qualifying orders.
    df_line_orders = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ].merge(
        df_orders_customer,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[["l_suppkey", "l_extendedprice", "l_discount", "c_nationkey"]]

    # Join suppliers and enforce c_nationkey = s_nationkey.
    df_joined = df_line_orders.merge(
        df_supplier_region,
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    df_joined = df_joined[df_joined["c_nationkey"] == df_joined["s_nationkey"]][
        ["s_nationkey", "l_extendedprice", "l_discount"]
    ]

    meta = cudf.DataFrame(
        {
            "s_nationkey": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
        }
    )

    partials = df_joined.map_partitions(
        _process_partition,
        meta=meta,
    )

    revenue_by_nation = (
        partials.groupby("s_nationkey")["revenue"]
        .sum()
        .compute()
        .reset_index()
    )

    nation_names = df_nation_region[["n_nationkey", "n_name"]].compute()

    result = nation_names.merge(
        revenue_by_nation,
        left_on="n_nationkey",
        right_on="s_nationkey",
        how="inner",
    )[["n_name", "revenue"]]

    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return result
