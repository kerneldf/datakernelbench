import torch
import cudf
import dask_cudf
import pandas as pd


def _query_core(
    l_shipday: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_quantity: torch.Tensor,
    start_day: int,
    end_day: int,
    discount_low: float,
    discount_high: float,
    quantity_limit: float,
) -> torch.Tensor:
    keep = (
        (l_shipday >= start_day)
        & (l_shipday < end_day)
        & (l_discount >= discount_low)
        & (l_discount <= discount_high)
        & (l_quantity < quantity_limit)
    )
    return torch.sum(l_extendedprice[keep] * l_discount[keep])


def _process_partition(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    discount_low: float,
    discount_high: float,
    quantity_limit: float,
) -> float:
    l_shipday = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    result = _query_core(
        torch.as_tensor(l_shipday.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
        discount_low,
        discount_high,
        quantity_limit,
    )
    return float(result.item())


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    discount_low: float = 0.05,
    discount_high: float = 0.07,
    quantity_limit: float = 24.0,
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice * l_discount) AS revenue
        FROM
            lineitem
        WHERE
            l_shipdate >= CAST('1994-01-01' AS date)
            AND l_shipdate < CAST('1995-01-01' AS date)
            AND l_discount BETWEEN 0.05 AND 0.07
            AND l_quantity < 24;

    Description:
        Computes TPC-H Q6-style revenue. Date literals are normalized once to
        integer day counts in run_query. Each dask-cuDF partition converts needed
        columns to Torch tensors, applies all predicates in pure Torch, computes a
        partition-local revenue sum, and run_query performs the final dask scalar
        reduction.

    Params:
        start_date (str): inclusive lower ship date bound.
        end_date (str): exclusive upper ship date bound.
        discount_low (float): inclusive lower discount bound.
        discount_high (float): inclusive upper discount bound.
        quantity_limit (float): exclusive quantity upper bound.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    df_lineitem = tables["lineitem"][
        ["l_shipdate", "l_extendedprice", "l_discount", "l_quantity"]
    ]

    partials = df_lineitem.map_partitions(
        _process_partition,
        start_day,
        end_day,
        discount_low,
        discount_high,
        quantity_limit,
        meta=float,
    )

    return float(partials.sum().compute())
