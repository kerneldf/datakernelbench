import re
import torch
import cudf
import dask_cudf


def _query_core_order_counts(
    o_custkey: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys, inverse = torch.unique(o_custkey, return_inverse=True)
    counts = torch.zeros(keys.shape[0], dtype=torch.int64, device=o_custkey.device)
    counts.scatter_add_(0, inverse, torch.ones_like(o_custkey, dtype=torch.int64))
    return keys, counts


def _process_partition_order_counts(
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    keys, counts = _query_core_order_counts(
        torch.as_tensor(df_part["o_custkey"].to_cupy(), dtype=torch.int64),
    )
    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series(keys),
            "c_count": cudf.Series(counts),
        }
    )


def _query_core_distribution(
    c_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys, inverse = torch.unique(c_count, return_inverse=True)
    counts = torch.zeros(keys.shape[0], dtype=torch.int64, device=c_count.device)
    counts.scatter_add_(0, inverse, torch.ones_like(c_count, dtype=torch.int64))
    return keys, counts


def _process_partition_distribution(
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    keys, counts = _query_core_distribution(
        torch.as_tensor(df_part["c_count"].to_cupy(), dtype=torch.int64),
    )
    return cudf.DataFrame(
        {
            "c_count": cudf.Series(keys),
            "custdist": cudf.Series(counts),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    comment_word_1: str = "special",
    comment_word_2: str = "requests",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_count,
            count(*) AS custdist
        FROM (
            SELECT
                c_custkey,
                count(o_orderkey)
            FROM
                customer
            LEFT OUTER JOIN orders ON c_custkey = o_custkey
                AND o_comment NOT LIKE '%special%requests%'
            GROUP BY
                c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY
            c_count
        ORDER BY
            custdist DESC,
            c_count DESC;

    Description:
        Implements TPC-H Q13-style customer order-count distribution.

        Orders whose comment matches the SQL LIKE pattern
        '%special%requests%' are excluded before counting. The qualifying
        orders are counted per customer using partition-local Torch groupby
        partials, followed by a global dask-cudf reduction. The customer table
        is then left-joined to those counts so customers with no qualifying
        orders receive c_count = 0. Finally, a second Torch partition-local
        groupby computes the distribution of customers by c_count, followed by
        a global dask-cudf reduction and final ordering.

    Params:
        comment_word_1 (str): First literal word in the excluded LIKE pattern.
        comment_word_2 (str): Second literal word in the excluded LIKE pattern.
    """
    df_customer = tables["customer"][["c_custkey"]]
    df_orders = tables["orders"][["o_custkey", "o_comment"]]

    comment_regex = f"{re.escape(comment_word_1)}.*{re.escape(comment_word_2)}"

    df_orders_filtered = df_orders[
        df_orders["o_comment"].str.contains(comment_regex, regex=True) == False
    ][["o_custkey"]]

    order_counts_meta = cudf.DataFrame(
        {
            "c_custkey": cudf.Series(dtype="int64"),
            "c_count": cudf.Series(dtype="int64"),
        }
    )

    order_count_partials = df_orders_filtered.map_partitions(
        _process_partition_order_counts,
        meta=order_counts_meta,
    )

    df_order_counts = (
        order_count_partials.groupby("c_custkey")["c_count"]
        .sum()
        .reset_index()
    )

    df_customer_counts = df_customer.merge(
        df_order_counts,
        on="c_custkey",
        how="left",
    )

    df_customer_counts = df_customer_counts.assign(
        c_count=df_customer_counts["c_count"].fillna(0).astype("int64")
    )[["c_count"]]

    distribution_meta = cudf.DataFrame(
        {
            "c_count": cudf.Series(dtype="int64"),
            "custdist": cudf.Series(dtype="int64"),
        }
    )

    distribution_partials = df_customer_counts.map_partitions(
        _process_partition_distribution,
        meta=distribution_meta,
    )

    result_ddf = (
        distribution_partials.groupby("c_count")["custdist"]
        .sum()
        .reset_index()
    )

    result = result_ddf.compute()

    if result.shape[0] == 0:
        return cudf.DataFrame(
            {
                "c_count": cudf.Series(dtype="int64"),
                "custdist": cudf.Series(dtype="int64"),
            }
        )

    result = result.sort_values(
        by=["custdist", "c_count"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return result
