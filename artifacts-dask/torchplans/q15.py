import torch
import cudf
import dask_cudf
import pandas as pd


def _query_core_revenue(
    l_suppkey: torch.Tensor,
    l_shipdate_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = (l_shipdate_day >= start_day) & (l_shipdate_day < end_day)

    supp = l_suppkey[keep]
    revenue = l_extendedprice[keep] * (1.0 - l_discount[keep])

    keys, inverse = torch.unique(supp, return_inverse=True)
    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=revenue.device)
    sums.scatter_add_(0, inverse, revenue)

    return keys, sums


def _process_partition_revenue(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    supplier_no, revenue_sum = _query_core_revenue(
        torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "supplier_no": cudf.Series(supplier_no),
            "revenue_sum": cudf.Series(revenue_sum),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1996-01-01",
    end_date: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
        WITH revenue AS (
            SELECT
                l_suppkey AS supplier_no,
                sum(l_extendedprice * (1 - l_discount)) AS total_revenue
            FROM lineitem
            WHERE
                l_shipdate >= CAST('1996-01-01' AS date)
                AND l_shipdate < CAST('1996-04-01' AS date)
            GROUP BY supplier_no
        )
        SELECT
            s_suppkey,
            s_name,
            s_address,
            s_phone,
            total_revenue
        FROM supplier, revenue
        WHERE
            s_suppkey = supplier_no
            AND total_revenue = (
                SELECT max(total_revenue)
                FROM revenue
            )
        ORDER BY s_suppkey;

    Description:
        Computes partition-local supplier revenue aggregates from lineitem in Torch,
        reduces those partial aggregates globally with dask-cuDF, finds the maximum
        total revenue, then joins the winning supplier rows with supplier and returns
        the ordered result.

    Params:
        start_date (str): inclusive lower l_shipdate bound.
        end_date (str): exclusive upper l_shipdate bound.
    """
    start_day = int((pd.Timestamp(start_date) - pd.Timestamp("1970-01-01")).days)
    end_day = int((pd.Timestamp(end_date) - pd.Timestamp("1970-01-01")).days)

    df_lineitem = tables["lineitem"][
        ["l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]
    ]

    revenue_meta = cudf.DataFrame(
        {
            "supplier_no": cudf.Series(dtype="int64"),
            "revenue_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = df_lineitem.map_partitions(
        _process_partition_revenue,
        start_day,
        end_day,
        meta=revenue_meta,
    )

    revenue_series = partials.groupby("supplier_no")["revenue_sum"].sum().compute()
    revenue_df = revenue_series.reset_index().rename(
        columns={"revenue_sum": "total_revenue"}
    )

    result_meta = cudf.DataFrame(
        {
            "s_suppkey": cudf.Series(dtype="int64"),
            "s_name": cudf.Series(dtype="object"),
            "s_address": cudf.Series(dtype="object"),
            "s_phone": cudf.Series(dtype="object"),
            "total_revenue": cudf.Series(dtype="float64"),
        }
    )

    if revenue_df.shape[0] == 0:
        return result_meta

    max_revenue = float(revenue_df["total_revenue"].max())
    top_revenue = revenue_df[revenue_df["total_revenue"] == max_revenue][
        ["supplier_no", "total_revenue"]
    ]

    df_top_revenue = dask_cudf.from_cudf(top_revenue, npartitions=1)

    df_supplier = tables["supplier"][
        ["s_suppkey", "s_name", "s_address", "s_phone"]
    ]

    result_ddf = df_supplier.merge(
        df_top_revenue,
        left_on="s_suppkey",
        right_on="supplier_no",
        how="inner",
    )[
        ["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]
    ]

    result = result_ddf.compute()
    result = result.sort_values("s_suppkey").reset_index(drop=True)

    return result
