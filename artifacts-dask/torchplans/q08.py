import numpy as np
import pandas as pd
import torch
import cudf
import dask_cudf


def _query_core_agg(
    order_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    is_target_nation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if order_day.numel() == 0:
        empty_year = torch.empty((0,), dtype=torch.int32, device=order_day.device)
        empty_sum = torch.empty((0,), dtype=torch.float64, device=l_extendedprice.device)
        return empty_year, empty_sum, empty_sum

    volume = l_extendedprice * (1.0 - l_discount)

    # Convert Unix day-counts to Gregorian years using pure tensor integer arithmetic.
    z = order_day.to(torch.int64) + 719468
    era = torch.div(z, 146097, rounding_mode="floor")
    doe = z - era * 146097
    yoe = torch.div(
        doe
        - torch.div(doe, 1460, rounding_mode="floor")
        + torch.div(doe, 36524, rounding_mode="floor")
        - torch.div(doe, 146096, rounding_mode="floor"),
        365,
        rounding_mode="floor",
    )
    y = yoe + era * 400
    doy = doe - (
        365 * yoe
        + torch.div(yoe, 4, rounding_mode="floor")
        - torch.div(yoe, 100, rounding_mode="floor")
    )
    mp = torch.div(5 * doy + 2, 153, rounding_mode="floor")
    month = torch.where(mp < 10, mp + 3, mp - 9)
    o_year = (y + (month <= 2).to(torch.int64)).to(torch.int32)

    keys, inverse = torch.unique(o_year, sorted=True, return_inverse=True)

    volume_sum = torch.zeros(keys.shape[0], dtype=torch.float64, device=volume.device)
    target_volume_sum = torch.zeros(keys.shape[0], dtype=torch.float64, device=volume.device)

    volume_sum.scatter_add_(0, inverse, volume)
    target_volume = torch.where(is_target_nation != 0, volume, torch.zeros_like(volume))
    target_volume_sum.scatter_add_(0, inverse, target_volume)

    return keys, target_volume_sum, volume_sum


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    order_day = (
        df_part["o_orderdate"]
        .astype("datetime64[s]")
        .astype("int64")
        // 86400
    ).astype("int32")

    keys, target_volume_sum, volume_sum = _query_core_agg(
        torch.as_tensor(order_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["is_target_nation"].to_cupy(), dtype=torch.int8),
    )

    return cudf.DataFrame(
        {
            "o_year": cudf.Series(keys),
            "target_volume_sum": cudf.Series(target_volume_sum),
            "volume_sum": cudf.Series(volume_sum),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    region_name: str = "AMERICA",
    target_nation: str = "BRAZIL",
    start_date: str = "1995-01-01",
    end_date: str = "1996-12-31",
    part_type: str = "ECONOMY ANODIZED STEEL",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            o_year,
            sum(CASE WHEN nation = 'BRAZIL' THEN volume ELSE 0 END) / sum(volume) AS mkt_share
        FROM (
            SELECT
                extract(year FROM o_orderdate) AS o_year,
                l_extendedprice * (1 - l_discount) AS volume,
                n2.n_name AS nation
            FROM
                part, supplier, lineitem, orders, customer, nation n1, nation n2, region
            WHERE
                p_partkey = l_partkey
                AND s_suppkey = l_suppkey
                AND l_orderkey = o_orderkey
                AND o_custkey = c_custkey
                AND c_nationkey = n1.n_nationkey
                AND n1.n_regionkey = r_regionkey
                AND r_name = 'AMERICA'
                AND s_nationkey = n2.n_nationkey
                AND o_orderdate BETWEEN CAST('1995-01-01' AS date)
                                    AND CAST('1996-12-31' AS date)
                AND p_type = 'ECONOMY ANODIZED STEEL'
        ) AS all_nations
        GROUP BY o_year
        ORDER BY o_year;

    Description:
        Implements TPC-H Q8-style market share. Dask-cuDF performs lazy filters,
        aliases, joins, and column pruning. A Torch partition kernel computes
        per-year partial sums for target-nation volume and total volume. Dask-cuDF
        then globally reduces the small partial aggregate and materializes the
        ordered result.

    Params:
        region_name (str): region filter literal, default 'AMERICA'.
        target_nation (str): supplier nation counted in numerator, default 'BRAZIL'.
        start_date (str): inclusive order date lower bound.
        end_date (str): inclusive order date upper bound.
        part_type (str): part type filter literal.
    """
    start_day: int = int(pd.to_datetime(start_date).value // (86400 * 1_000_000_000))
    end_day: int = int(pd.to_datetime(end_date).value // (86400 * 1_000_000_000))

    start_ts = np.datetime64("1970-01-01", "s") + np.timedelta64(start_day * 86400, "s")
    end_ts = np.datetime64("1970-01-01", "s") + np.timedelta64(end_day * 86400, "s")

    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    df_part_filtered = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    df_region_filtered = df_region[df_region["r_name"] == region_name][["r_regionkey"]]

    df_nation_n1 = df_nation[["n_nationkey", "n_regionkey"]].merge(
        df_region_filtered,
        left_on="n_regionkey",
        right_on="r_regionkey",
    )[["n_nationkey"]].rename(columns={"n_nationkey": "c_nationkey"})

    df_customer_region = df_customer[["c_custkey", "c_nationkey"]].merge(
        df_nation_n1,
        on="c_nationkey",
    )[["c_custkey"]]

    df_orders_filtered = df_orders[
        (df_orders["o_orderdate"] >= start_ts) & (df_orders["o_orderdate"] <= end_ts)
    ][["o_orderkey", "o_custkey", "o_orderdate"]]

    df_orders_region = df_orders_filtered.merge(
        df_customer_region,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "o_orderdate"]]

    df_nation_n2 = df_nation[["n_nationkey", "n_name"]].rename(
        columns={"n_nationkey": "s_nationkey", "n_name": "nation"}
    )

    df_supplier_nation = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        df_nation_n2,
        on="s_nationkey",
    )[["s_suppkey", "nation"]]

    df_lineitem_part = df_lineitem[
        ["l_orderkey", "l_partkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ].merge(
        df_part_filtered,
        left_on="l_partkey",
        right_on="p_partkey",
    )[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]]

    joined = df_lineitem_part.merge(
        df_orders_region,
        left_on="l_orderkey",
        right_on="o_orderkey",
    ).merge(
        df_supplier_nation,
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    projected = joined.assign(
        is_target_nation=(joined["nation"] == target_nation).astype("int8")
    )[["o_orderdate", "l_extendedprice", "l_discount", "is_target_nation"]]

    meta = cudf.DataFrame(
        {
            "o_year": cudf.Series(dtype="int32"),
            "target_volume_sum": cudf.Series(dtype="float64"),
            "volume_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = projected.map_partitions(
        _process_partition_agg,
        meta=meta,
    )

    reduced = partials.groupby("o_year").agg(
        {
            "target_volume_sum": "sum",
            "volume_sum": "sum",
        }
    ).compute().reset_index()

    if reduced.shape[0] == 0:
        return cudf.DataFrame(
            {
                "o_year": cudf.Series(dtype="int32"),
                "mkt_share": cudf.Series(dtype="float64"),
            }
        )

    reduced["mkt_share"] = reduced["target_volume_sum"] / reduced["volume_sum"]

    return reduced[["o_year", "mkt_share"]].sort_values("o_year").reset_index(drop=True)
