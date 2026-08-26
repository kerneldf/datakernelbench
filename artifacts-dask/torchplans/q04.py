import torch
import cudf
import dask_cudf
import pandas as pd
import cupy as cp


def _query_core_lineitem(
    l_orderkey: torch.Tensor,
    l_commit_day: torch.Tensor,
    l_receipt_day: torch.Tensor,
) -> torch.Tensor:
    keep = l_commit_day < l_receipt_day
    qualifying_keys = l_orderkey[keep]
    if qualifying_keys.numel() == 0:
        return qualifying_keys
    return torch.unique(qualifying_keys)


def _process_partition_lineitem(df_part: cudf.DataFrame) -> cudf.DataFrame:
    df_work = df_part.reset_index(drop=True)

    commit_day = (df_work["l_commitdate"].astype("int64") // 86400).astype("int32")
    receipt_day = (df_work["l_receiptdate"].astype("int64") // 86400).astype("int32")

    orderkeys = _query_core_lineitem(
        torch.as_tensor(df_work["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(commit_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(receipt_day.to_cupy(), dtype=torch.int32),
    )

    return cudf.DataFrame({"o_orderkey": cudf.Series(orderkeys)})


def _query_core_orders(
    o_orderkey: torch.Tensor,
    o_order_day: torch.Tensor,
    priority_code: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = (
        (o_order_day >= start_day)
        & (o_order_day < end_day)
        & (priority_code >= 0)
    )
    return o_orderkey[keep], priority_code[keep]


def _process_partition_orders(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    priority_labels: tuple[str, ...],
) -> cudf.DataFrame:
    df_work = df_part.reset_index(drop=True)
    n_rows = int(df_work.shape[0])

    priority_code_s = cudf.Series(cp.full(n_rows, -1, dtype=cp.int32))
    priority_values = df_work["o_orderpriority"].reset_index(drop=True)

    for code, label in enumerate(priority_labels):
        is_match = priority_values == label
        priority_code_s = priority_code_s.where(~is_match, other=code)

    order_day = (df_work["o_orderdate"].astype("int64") // 86400).astype("int32")

    orderkeys, codes = _query_core_orders(
        torch.as_tensor(df_work["o_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(order_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(priority_code_s.to_cupy(), dtype=torch.int32),
        start_day,
        end_day,
    )

    return cudf.DataFrame({
        "o_orderkey": cudf.Series(orderkeys),
        "priority_code": cudf.Series(codes),
    })


def _query_core_agg(
    priority_code: torch.Tensor,
    n_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    codes = torch.arange(
        n_priorities,
        device=priority_code.device,
        dtype=torch.int32,
    )

    if priority_code.numel() == 0:
        counts = torch.zeros(
            n_priorities,
            device=priority_code.device,
            dtype=torch.int64,
        )
    else:
        counts = torch.bincount(
            priority_code.to(torch.int64),
            minlength=n_priorities,
        ).to(torch.int64)

    return codes, counts[:n_priorities]


def _process_partition_agg(
    df_part: cudf.DataFrame,
    n_priorities: int,
) -> cudf.DataFrame:
    codes, counts = _query_core_agg(
        torch.as_tensor(df_part["priority_code"].to_cupy(), dtype=torch.int32),
        n_priorities,
    )

    return cudf.DataFrame({
        "priority_code": cudf.Series(codes),
        "order_count": cudf.Series(counts),
    })


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    order_start_date: str = "1993-07-01",
    order_end_date: str = "1993-10-01",
    priority_labels: tuple[str, ...] = (
        "1-URGENT",
        "2-HIGH",
        "3-MEDIUM",
        "4-NOT SPECIFIED",
        "5-LOW",
    ),
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            o_orderpriority,
            count(*) AS order_count
        FROM
            orders
        WHERE
            o_orderdate >= CAST('1993-07-01' AS date)
            AND o_orderdate < CAST('1993-10-01' AS date)
            AND EXISTS (
                SELECT
                    *
                FROM
                    lineitem
                WHERE
                    l_orderkey = o_orderkey
                    AND l_commitdate < l_receiptdate)
        GROUP BY
            o_orderpriority
        ORDER BY
            o_orderpriority;

    Description:
        Implements the EXISTS predicate as a lazy dask-cudf semi-join. The lineitem
        stage uses Torch to find order keys with at least one late/qualifying line
        where l_commitdate < l_receiptdate, then globally de-duplicates those keys.
        The orders stage uses Torch to normalize and filter order dates and encode
        o_orderpriority into compact integer codes. After the semi-join, a final
        Torch partition-local aggregation counts rows per priority code; dask-cudf
        performs the small global reduction, and the result is decoded back to
        o_orderpriority strings and sorted.

    Params:
        order_start_date (str): Inclusive lower bound for o_orderdate.
        order_end_date (str): Exclusive upper bound for o_orderdate.
        priority_labels (tuple[str, ...]): Stable TPC-H order-priority domain used
            to encode string group keys as integer tensor codes.
    """
    start_day = int(pd.Timestamp(order_start_date).value // 86_400_000_000_000)
    end_day = int(pd.Timestamp(order_end_date).value // 86_400_000_000_000)
    n_priorities = int(len(priority_labels))

    df_lineitem = tables["lineitem"][
        ["l_orderkey", "l_commitdate", "l_receiptdate"]
    ]

    meta_lineitem = cudf.DataFrame({
        "o_orderkey": cudf.Series(dtype="int64"),
    })

    qualifying_orderkeys = (
        df_lineitem.map_partitions(
            _process_partition_lineitem,
            meta=meta_lineitem,
        )
        .drop_duplicates(subset=["o_orderkey"])
    )

    df_orders = tables["orders"][
        ["o_orderkey", "o_orderdate", "o_orderpriority"]
    ]

    meta_orders = cudf.DataFrame({
        "o_orderkey": cudf.Series(dtype="int64"),
        "priority_code": cudf.Series(dtype="int32"),
    })

    filtered_orders = df_orders.map_partitions(
        _process_partition_orders,
        start_day,
        end_day,
        priority_labels,
        meta=meta_orders,
    )

    semi_joined = filtered_orders.merge(
        qualifying_orderkeys,
        on="o_orderkey",
        how="inner",
    )[["priority_code"]]

    meta_counts = cudf.DataFrame({
        "priority_code": cudf.Series(dtype="int32"),
        "order_count": cudf.Series(dtype="int64"),
    })

    partial_counts = semi_joined.map_partitions(
        _process_partition_agg,
        n_priorities,
        meta=meta_counts,
    )

    reduced = (
        partial_counts.groupby("priority_code")["order_count"]
        .sum()
        .reset_index()
        .compute()
    )

    reduced = reduced[reduced["order_count"] > 0]

    priority_lookup = cudf.DataFrame({
        "priority_code": cudf.Series(
            list(range(n_priorities)),
            dtype="int32",
        ),
        "o_orderpriority": cudf.Series(
            list(priority_labels),
            dtype="object",
        ),
    })

    result = priority_lookup.merge(
        reduced,
        on="priority_code",
        how="inner",
    )[["o_orderpriority", "order_count"]]

    result["order_count"] = result["order_count"].astype("int64")

    return result.sort_values("o_orderpriority").reset_index(drop=True)
