import torch
import cudf
import dask_cudf
import pandas as pd


def _query_core_date(
    l_ship_day: torch.Tensor,
    l_partkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = (l_ship_day >= start_day) & (l_ship_day < end_day)
    revenue = l_extendedprice * (1.0 - l_discount)
    return l_partkey[keep], revenue[keep]


def _process_partition_date(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    l_ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    partkey_t, revenue_t = _query_core_date(
        torch.as_tensor(l_ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "l_partkey": cudf.Series(partkey_t),
            "revenue": cudf.Series(revenue_t),
        }
    )


def _query_core_agg(
    revenue: torch.Tensor,
    is_promo: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    denom_sum = torch.sum(revenue)
    promo_sum = torch.sum(torch.where(is_promo != 0, revenue, torch.zeros_like(revenue)))
    return promo_sum.reshape(1), denom_sum.reshape(1)


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    promo_sum_t, denom_sum_t = _query_core_agg(
        torch.as_tensor(df_part["revenue"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["is_promo"].to_cupy(), dtype=torch.int8),
    )

    return cudf.DataFrame(
        {
            "promo_sum": cudf.Series(promo_sum_t),
            "denom_sum": cudf.Series(denom_sum_t),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1995-09-01",
    end_date: str = "1995-10-01",
    promo_prefix: str = "PROMO",
) -> float:
    """
    SQL:
        SELECT
            100.00 * sum(
                CASE WHEN p_type LIKE 'PROMO%' THEN
                    l_extendedprice * (1 - l_discount)
                ELSE
                    0
                END
            ) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue
        FROM
            lineitem,
            part
        WHERE
            l_partkey = p_partkey
            AND l_shipdate >= date '1995-09-01'
            AND l_shipdate < CAST('1995-10-01' AS date);

    Description:
        Computes TPC-H Q14 promo revenue. The lineitem date predicate and revenue projection are
        applied partition-locally in Torch. The part table is lazily projected to a compact
        p_partkey/is_promo representation using the LIKE 'PROMO%' prefix predicate. Dask performs
        the lazy join on part keys, then Torch computes partition-local numerator and denominator
        sums. The final scalar ratio is reduced on the driver.

    Params:
        start_date (str): inclusive lower shipdate bound.
        end_date (str): exclusive upper shipdate bound.
        promo_prefix (str): prefix implementing p_type LIKE '<prefix>%'.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    df_lineitem = tables["lineitem"][
        ["l_partkey", "l_shipdate", "l_extendedprice", "l_discount"]
    ]

    meta_lineitem = cudf.DataFrame(
        {
            "l_partkey": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
        }
    )

    df_lineitem_filtered = df_lineitem.map_partitions(
        _process_partition_date,
        start_day,
        end_day,
        meta=meta_lineitem,
    )

    df_part = tables["part"][["p_partkey", "p_type"]]
    df_part = df_part.assign(
        is_promo=df_part["p_type"].str.startswith(promo_prefix).astype("int8")
    )[["p_partkey", "is_promo"]]

    joined = df_lineitem_filtered.merge(
        df_part,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )[["revenue", "is_promo"]]

    meta_agg = cudf.DataFrame(
        {
            "promo_sum": cudf.Series(dtype="float64"),
            "denom_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        meta=meta_agg,
    )

    totals = partials.sum().compute()
    promo_sum = float(totals["promo_sum"])
    denom_sum = float(totals["denom_sum"])

    if denom_sum == 0.0:
        return 0.0

    return float(100.0 * promo_sum / denom_sum)
