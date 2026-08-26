import torch
import cudf
import dask_cudf
import numpy as np


def _days_to_year(days: torch.Tensor) -> torch.Tensor:
    # Vectorized Howard Hinnant civil-date conversion.
    z = days.to(torch.int64) + 719468
    era = torch.div(
        torch.where(z >= 0, z, z - 146096),
        146097,
        rounding_mode="floor",
    )
    doe = z - era * 146097
    yoe = torch.div(
        doe
        - torch.div(doe, 1460, rounding_mode="floor")
        + torch.div(doe, 36524, rounding_mode="floor")
        - torch.div(doe, 146096, rounding_mode="floor"),
        365,
        rounding_mode="floor",
    )
    year = yoe + era * 400
    doy = doe - (
        365 * yoe
        + torch.div(yoe, 4, rounding_mode="floor")
        - torch.div(yoe, 100, rounding_mode="floor")
    )
    mp = torch.div(5 * doy + 2, 153, rounding_mode="floor")
    month = torch.where(mp < 10, mp + 3, mp - 9)
    year = year + (month <= 2).to(torch.int64)
    return year.to(torch.int32)


def _query_core(
    supp_code: torch.Tensor,
    cust_code: torch.Tensor,
    ship_day: torch.Tensor,
    extendedprice: torch.Tensor,
    discount: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    keep = (
        (ship_day >= start_day)
        & (ship_day <= end_day)
        & (supp_code != cust_code)
    )

    supp_k = supp_code[keep].to(torch.int64)
    cust_k = cust_code[keep].to(torch.int64)
    year_k = _days_to_year(ship_day[keep]).to(torch.int64)
    volume = extendedprice[keep] * (1.0 - discount[keep])

    # supp_code and cust_code are 0/1; pack pair + year into one integer key.
    packed = ((supp_k * 2 + cust_k) * 10000) + year_k

    keys, inverse = torch.unique(packed, return_inverse=True)
    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=volume.device)
    sums.scatter_add_(0, inverse, volume.to(torch.float64))

    pair = torch.div(keys, 10000, rounding_mode="floor")
    l_year = (keys - pair * 10000).to(torch.int32)
    out_supp = torch.div(pair, 2, rounding_mode="floor").to(torch.int8)
    out_cust = (pair - torch.div(pair, 2, rounding_mode="floor") * 2).to(torch.int8)

    return out_supp, out_cust, l_year, sums


def _process_partition(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    supp_code, cust_code, l_year, revenue_sum = _query_core(
        torch.as_tensor(df_part["supp_code"].to_cupy(), dtype=torch.int8),
        torch.as_tensor(df_part["cust_code"].to_cupy(), dtype=torch.int8),
        torch.as_tensor(ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "supp_code": cudf.Series(supp_code),
            "cust_code": cudf.Series(cust_code),
            "l_year": cudf.Series(l_year),
            "revenue_sum": cudf.Series(revenue_sum),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    nation1: str = "FRANCE",
    nation2: str = "GERMANY",
    start_date: str = "1995-01-01",
    end_date: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            supp_nation,
            cust_nation,
            l_year,
            sum(volume) AS revenue
        FROM (
            SELECT
                n1.n_name AS supp_nation,
                n2.n_name AS cust_nation,
                extract(year FROM l_shipdate) AS l_year,
                l_extendedprice * (1 - l_discount) AS volume
            FROM
                supplier,
                lineitem,
                orders,
                customer,
                nation n1,
                nation n2
            WHERE
                s_suppkey = l_suppkey
                AND o_orderkey = l_orderkey
                AND c_custkey = o_custkey
                AND s_nationkey = n1.n_nationkey
                AND c_nationkey = n2.n_nationkey
                AND ((n1.n_name = 'FRANCE' AND n2.n_name = 'GERMANY')
                  OR (n1.n_name = 'GERMANY' AND n2.n_name = 'FRANCE'))
                AND l_shipdate BETWEEN CAST('1995-01-01' AS date)
                                   AND CAST('1996-12-31' AS date)
        ) AS shipping
        GROUP BY
            supp_nation,
            cust_nation,
            l_year
        ORDER BY
            supp_nation,
            cust_nation,
            l_year;

    Description:
        Implements TPC-H Q7-style bilateral shipping revenue. Nation names are encoded
        into compact integer codes on the dimension side, dask-cuDF performs the lazy
        joins and pruning, Torch computes partition-local revenue groupby partials,
        and dask-cuDF performs the final small global reduction.

    Params:
        nation1 (str): first nation literal, default 'FRANCE'.
        nation2 (str): second nation literal, default 'GERMANY'.
        start_date (str): inclusive ship-date lower bound.
        end_date (str): inclusive ship-date upper bound.
    """
    start_day = int(np.datetime64(start_date, "D").astype("int64"))
    end_day = int(np.datetime64(end_date, "D").astype("int64"))
    start_ts = np.datetime64(start_date, "s")
    end_ts = np.datetime64(end_date, "s")

    df_nation = tables["nation"][["n_nationkey", "n_name"]]

    df_nation_1 = (
        df_nation[df_nation["n_name"] == nation1][["n_nationkey"]]
        .assign(n_code=0)
    )
    df_nation_1["n_code"] = df_nation_1["n_code"].astype("int8")

    df_nation_2 = (
        df_nation[df_nation["n_name"] == nation2][["n_nationkey"]]
        .assign(n_code=1)
    )
    df_nation_2["n_code"] = df_nation_2["n_code"].astype("int8")

    df_nation_codes = dask_cudf.concat([df_nation_1, df_nation_2])

    df_nation_supp = df_nation_codes.rename(
        columns={"n_nationkey": "s_nationkey", "n_code": "supp_code"}
    )
    df_nation_cust = df_nation_codes.rename(
        columns={"n_nationkey": "c_nationkey", "n_code": "cust_code"}
    )

    df_supplier = tables["supplier"][["s_suppkey", "s_nationkey"]]
    df_supplier = df_supplier.merge(df_nation_supp, on="s_nationkey", how="inner")[
        ["s_suppkey", "supp_code"]
    ]

    df_customer = tables["customer"][["c_custkey", "c_nationkey"]]
    df_customer = df_customer.merge(df_nation_cust, on="c_nationkey", how="inner")[
        ["c_custkey", "cust_code"]
    ]

    df_orders = tables["orders"][["o_orderkey", "o_custkey"]]
    df_orders = df_orders.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )[["o_orderkey", "cust_code"]]

    df_lineitem = tables["lineitem"][
        [
            "l_orderkey",
            "l_suppkey",
            "l_shipdate",
            "l_extendedprice",
            "l_discount",
        ]
    ]
    df_lineitem = df_lineitem[
        (df_lineitem["l_shipdate"] >= start_ts)
        & (df_lineitem["l_shipdate"] <= end_ts)
    ]

    joined = df_lineitem.merge(
        df_supplier,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )[
        [
            "l_orderkey",
            "l_shipdate",
            "l_extendedprice",
            "l_discount",
            "supp_code",
        ]
    ]

    joined = joined.merge(
        df_orders,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )[
        [
            "supp_code",
            "cust_code",
            "l_shipdate",
            "l_extendedprice",
            "l_discount",
        ]
    ]

    # For the two distinct nation literals in the SQL OR predicate, only cross-pairs survive.
    if nation1 != nation2:
        joined = joined[joined["supp_code"] != joined["cust_code"]]

    meta = cudf.DataFrame(
        {
            "supp_code": cudf.Series(dtype="int8"),
            "cust_code": cudf.Series(dtype="int8"),
            "l_year": cudf.Series(dtype="int32"),
            "revenue_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition,
        start_day,
        end_day,
        meta=meta,
    )

    out = (
        partials.groupby(["supp_code", "cust_code", "l_year"])["revenue_sum"]
        .sum()
        .compute()
        .reset_index()
        .rename(columns={"revenue_sum": "revenue"})
    )

    if out.shape[0] == 0:
        return cudf.DataFrame(
            {
                "supp_nation": cudf.Series([], dtype="object"),
                "cust_nation": cudf.Series([], dtype="object"),
                "l_year": cudf.Series([], dtype="int32"),
                "revenue": cudf.Series([], dtype="float64"),
            }
        )

    out["supp_nation"] = nation1
    out.loc[out["supp_code"] == 1, "supp_nation"] = nation2

    out["cust_nation"] = nation1
    out.loc[out["cust_code"] == 1, "cust_nation"] = nation2

    out = out[["supp_nation", "cust_nation", "l_year", "revenue"]]
    out = out.sort_values(
        ["supp_nation", "cust_nation", "l_year"]
    ).reset_index(drop=True)

    return out
