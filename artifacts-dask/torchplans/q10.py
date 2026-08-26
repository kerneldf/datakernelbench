import torch
import cudf
import dask_cudf
import pandas as pd


def _query_core_agg(
    o_custkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    revenue = l_extendedprice * (1.0 - l_discount)

    keys, inverse = torch.unique(o_custkey, return_inverse=True)
    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=revenue.device)
    sums.scatter_add_(0, inverse, revenue)

    return keys, sums


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    keys, sums = _query_core_agg(
        torch.as_tensor(df_part["o_custkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
    )

    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series(keys),
            "revenue": cudf.Series(sums),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1993-10-01",
    end_date: str = "1994-01-01",
    returnflag: str = "R",
    limit_count: int = 20,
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
        Implements TPC-H Q10-style returned-item customer revenue ranking.
        Orders are date-filtered lazily in dask-cuDF, lineitems are return-flag-filtered
        lazily, and the large orders-lineitem join remains lazy. Each joined partition
        computes customer-local revenue sums using Torch tensor algebra. Dask-cuDF then
        globally reduces the partial customer revenues, joins the compact result with
        customer and nation attributes, and returns the top revenue rows.

    Params:
        start_date (str): inclusive lower order date bound, default '1993-10-01'.
        end_date (str): exclusive upper order date bound, default '1994-01-01'.
        returnflag (str): lineitem return flag literal, default 'R'.
        limit_count (int): number of rows to return, default 20.
    """
    start_day = int(pd.Timestamp(start_date).value // 86_400_000_000_000)
    end_day = int(pd.Timestamp(end_date).value // 86_400_000_000_000)

    if limit_count <= 0:
        return cudf.DataFrame(
            {
                "c_custkey": cudf.Series(dtype="int64"),
                "c_name": cudf.Series(dtype="object"),
                "revenue": cudf.Series(dtype="float64"),
                "c_acctbal": cudf.Series(dtype="float64"),
                "n_name": cudf.Series(dtype="object"),
                "c_address": cudf.Series(dtype="object"),
                "c_phone": cudf.Series(dtype="object"),
                "c_comment": cudf.Series(dtype="object"),
            }
        )

    df_orders = tables["orders"]
    order_day = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    df_orders = df_orders.assign(_o_order_day=order_day)
    df_orders = df_orders[
        (df_orders["_o_order_day"] >= start_day)
        & (df_orders["_o_order_day"] < end_day)
    ][["o_orderkey", "o_custkey"]]

    df_lineitem = tables["lineitem"]
    df_lineitem = df_lineitem[df_lineitem["l_returnflag"] == returnflag][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]

    joined_line_orders = df_lineitem.merge(
        df_orders,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[["o_custkey", "l_extendedprice", "l_discount"]]

    meta_partial = cudf.DataFrame(
        {
            "c_custkey": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
        }
    )

    partials = joined_line_orders.map_partitions(
        _process_partition_agg,
        meta=meta_partial,
    )

    revenue_by_customer = partials.groupby("c_custkey")["revenue"].sum().reset_index()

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

    df_nation = tables["nation"][["n_nationkey", "n_name"]]

    df_customer_nation = df_customer.merge(
        df_nation,
        left_on="c_nationkey",
        right_on="n_nationkey",
    )[
        [
            "c_custkey",
            "c_name",
            "c_acctbal",
            "n_name",
            "c_address",
            "c_phone",
            "c_comment",
        ]
    ]

    final_ddf = revenue_by_customer.merge(
        df_customer_nation,
        on="c_custkey",
    )[
        [
            "c_custkey",
            "c_name",
            "revenue",
            "c_acctbal",
            "n_name",
            "c_address",
            "c_phone",
            "c_comment",
        ]
    ]

    result = final_ddf.nlargest(limit_count, columns="revenue").compute()
    return result.reset_index(drop=True)
