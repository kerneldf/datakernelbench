import torch
import cudf
import dask_cudf
import pandas as pd


def _query_core_agg(
    shipmode_code: torch.Tensor,
    high_priority: torch.Tensor,
    ship_day: torch.Tensor,
    commit_day: torch.Tensor,
    receipt_day: torch.Tensor,
    receipt_start_day: int,
    receipt_end_day: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    keep = (
        (commit_day < receipt_day)
        & (ship_day < commit_day)
        & (receipt_day >= receipt_start_day)
        & (receipt_day < receipt_end_day)
    )

    codes = shipmode_code[keep].to(torch.int64)
    high = high_priority[keep].to(torch.int64)

    keys, inverse = torch.unique(codes, return_inverse=True)

    high_counts = torch.zeros(keys.shape[0], dtype=torch.int64, device=codes.device)
    row_counts = torch.zeros(keys.shape[0], dtype=torch.int64, device=codes.device)

    high_counts.scatter_add_(0, inverse, high)
    row_counts.scatter_add_(0, inverse, torch.ones_like(high, dtype=torch.int64))

    low_counts = row_counts - high_counts
    return keys.to(torch.int8), high_counts, low_counts


def _process_partition_agg(
    df_part: cudf.DataFrame,
    shipmode2: str,
    high_priority1: str,
    high_priority2: str,
    receipt_start_day: int,
    receipt_end_day: int,
) -> cudf.DataFrame:
    shipmode_code_s = (df_part["l_shipmode"] == shipmode2).astype("int8")

    high_priority_s = (
        (df_part["o_orderpriority"] == high_priority1)
        | (df_part["o_orderpriority"] == high_priority2)
    ).astype("int8")

    ship_day_s = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")
    commit_day_s = (df_part["l_commitdate"].astype("int64") // 86400).astype("int32")
    receipt_day_s = (df_part["l_receiptdate"].astype("int64") // 86400).astype("int32")

    keys, high_counts, low_counts = _query_core_agg(
        torch.as_tensor(shipmode_code_s.to_cupy(), dtype=torch.int8),
        torch.as_tensor(high_priority_s.to_cupy(), dtype=torch.int8),
        torch.as_tensor(ship_day_s.to_cupy(), dtype=torch.int32),
        torch.as_tensor(commit_day_s.to_cupy(), dtype=torch.int32),
        torch.as_tensor(receipt_day_s.to_cupy(), dtype=torch.int32),
        receipt_start_day,
        receipt_end_day,
    )

    return cudf.DataFrame(
        {
            "shipmode_code": cudf.Series(keys),
            "high_line_count": cudf.Series(high_counts),
            "low_line_count": cudf.Series(low_counts),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    shipmode1: str = "MAIL",
    shipmode2: str = "SHIP",
    high_priority1: str = "1-URGENT",
    high_priority2: str = "2-HIGH",
    receipt_start_date: str = "1994-01-01",
    receipt_end_date: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_shipmode,
            SUM(CASE WHEN o_orderpriority = '1-URGENT'
                      OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count,
            SUM(CASE WHEN o_orderpriority <> '1-URGENT'
                      AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count
        FROM orders, lineitem
        WHERE
            o_orderkey = l_orderkey
            AND l_shipmode IN ('MAIL', 'SHIP')
            AND l_commitdate < l_receiptdate
            AND l_shipdate < l_commitdate
            AND l_receiptdate >= CAST('1994-01-01' AS date)
            AND l_receiptdate < CAST('1995-01-01' AS date)
        GROUP BY l_shipmode
        ORDER BY l_shipmode;

    Description:
        Lazily filters lineitem by the two ship modes, joins to orders on order key using dask-cuDF,
        then applies date predicates and computes partition-local Torch aggregates for high/low
        priority line counts by encoded ship mode. The small partial aggregates are reduced globally
        with dask-cuDF and materialized as an ordered cuDF DataFrame.

    Params:
        shipmode1 (str): first l_shipmode literal, default 'MAIL'.
        shipmode2 (str): second l_shipmode literal, default 'SHIP'.
        high_priority1 (str): first high-priority o_orderpriority literal, default '1-URGENT'.
        high_priority2 (str): second high-priority o_orderpriority literal, default '2-HIGH'.
        receipt_start_date (str): inclusive lower l_receiptdate bound.
        receipt_end_date (str): exclusive upper l_receiptdate bound.
    """
    receipt_start_day = int(pd.to_datetime(receipt_start_date).timestamp() // 86400)
    receipt_end_day = int(pd.to_datetime(receipt_end_date).timestamp() // 86400)

    df_orders = tables["orders"][["o_orderkey", "o_orderpriority"]]

    df_lineitem = tables["lineitem"]
    df_lineitem = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])][
        [
            "l_orderkey",
            "l_shipmode",
            "l_shipdate",
            "l_commitdate",
            "l_receiptdate",
        ]
    ]

    joined = df_lineitem.merge(
        df_orders,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )[
        [
            "l_shipmode",
            "l_shipdate",
            "l_commitdate",
            "l_receiptdate",
            "o_orderpriority",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "shipmode_code": cudf.Series(dtype="int8"),
            "high_line_count": cudf.Series(dtype="int64"),
            "low_line_count": cudf.Series(dtype="int64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        shipmode2,
        high_priority1,
        high_priority2,
        receipt_start_day,
        receipt_end_day,
        meta=meta,
    )

    reduced = partials.groupby("shipmode_code").agg(
        {
            "high_line_count": "sum",
            "low_line_count": "sum",
        }
    )

    result = reduced.compute().reset_index()

    if result.shape[0] == 0:
        return cudf.DataFrame(
            {
                "l_shipmode": cudf.Series(dtype="object"),
                "high_line_count": cudf.Series(dtype="int64"),
                "low_line_count": cudf.Series(dtype="int64"),
            }
        )

    result_pd = result.to_pandas()
    result_pd["l_shipmode"] = result_pd["shipmode_code"].map(
        {
            0: shipmode1,
            1: shipmode2,
        }
    )

    result_pd = result_pd[
        ["l_shipmode", "high_line_count", "low_line_count"]
    ].sort_values("l_shipmode").reset_index(drop=True)

    return cudf.from_pandas(result_pd)
