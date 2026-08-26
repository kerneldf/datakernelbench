import torch
import cudf
import dask_cudf


def _query_core_agg(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys, inverse = torch.unique(l_orderkey, return_inverse=True)
    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=l_quantity.device)
    sums.scatter_add_(0, inverse, l_quantity)
    return keys, sums


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    keys, sums = _query_core_agg(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
    )
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(keys),
            "quantity_sum": cudf.Series(sums),
        }
    )


def _query_core_topk(
    o_totalprice: torch.Tensor,
    o_orderdate_value: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    n = int(o_totalprice.shape[0])
    if n == 0 or limit <= 0:
        return torch.zeros(n, dtype=torch.bool, device=o_totalprice.device)

    k = min(limit, n)

    # Lexicographic local top-k for:
    #   ORDER BY o_totalprice DESC, o_orderdate ASC
    # Stable-sort by secondary key first, then primary key.
    date_order = torch.argsort(o_orderdate_value, descending=False, stable=True)
    price_order_rel = torch.argsort(o_totalprice[date_order], descending=True, stable=True)
    top_idx = date_order[price_order_rel[:k]]

    keep = torch.zeros(n, dtype=torch.bool, device=o_totalprice.device)
    keep[top_idx] = True
    return keep


def _process_partition_topk(df_part: cudf.DataFrame, limit: int) -> cudf.DataFrame:
    if df_part.shape[0] == 0 or limit <= 0:
        return df_part.head(0)

    df_work = df_part.reset_index(drop=True)

    # Date columns are datetime64[s] by dataset convention; int64 preserves ordering.
    o_orderdate_value = df_work["o_orderdate"].astype("int64")

    keep = _query_core_topk(
        torch.as_tensor(df_work["o_totalprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(o_orderdate_value.to_cupy(), dtype=torch.int64),
        limit,
    )

    return df_work[cudf.Series(keep)].reset_index(drop=True)


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    min_total_quantity: float = 300.0,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_name,
            c_custkey,
            o_orderkey,
            o_orderdate,
            o_totalprice,
            sum(l_quantity)
        FROM
            customer,
            orders,
            lineitem
        WHERE
            o_orderkey IN (
                SELECT
                    l_orderkey
                FROM
                    lineitem
                GROUP BY
                    l_orderkey
                HAVING
                    sum(l_quantity) > 300)
            AND c_custkey = o_custkey
            AND o_orderkey = l_orderkey
        GROUP BY
            c_name,
            c_custkey,
            o_orderkey,
            o_orderdate,
            o_totalprice
        ORDER BY
            o_totalprice DESC,
            o_orderdate
        LIMIT 100;

    Description:
        Implements the TPC-H Q18-style query using a two-stage plan.
        First, lineitem is scanned once and partition-local Torch groupby partials
        compute SUM(l_quantity) by l_orderkey. Dask performs the global reduce and
        filters orders whose total quantity exceeds the HAVING threshold. Because
        the outer SUM(l_quantity) over each qualifying order is identical to the
        subquery aggregate, the plan reuses that aggregate instead of rejoining the
        full lineitem table. The qualifying orders are then joined lazily with
        orders and customer. A Torch local top-k stage reduces each partition before
        the final materialized global ORDER BY/LIMIT.

    Params:
        min_total_quantity (float): HAVING threshold for SUM(l_quantity), default 300.0.
        limit (int): final LIMIT value, default 100.
    """
    meta_qty = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "quantity_sum": cudf.Series(dtype="float64"),
        }
    )

    meta_out = cudf.DataFrame(
        {
            "c_name": cudf.Series(dtype="object"),
            "c_custkey": cudf.Series(dtype="int64"),
            "o_orderkey": cudf.Series(dtype="int64"),
            "o_orderdate": cudf.Series(dtype="datetime64[s]"),
            "o_totalprice": cudf.Series(dtype="float64"),
            "sum(l_quantity)": cudf.Series(dtype="float64"),
        }
    )

    if limit <= 0:
        return meta_out

    df_lineitem = tables["lineitem"][["l_orderkey", "l_quantity"]]

    partial_qty = df_lineitem.map_partitions(
        _process_partition_agg,
        meta=meta_qty,
    )

    order_qty = partial_qty.groupby("l_orderkey")["quantity_sum"].sum().reset_index()
    qualifying_orders = order_qty[order_qty["quantity_sum"] > min_total_quantity]

    df_orders = tables["orders"][
        ["o_orderkey", "o_custkey", "o_orderdate", "o_totalprice"]
    ]
    df_customer = tables["customer"][["c_custkey", "c_name"]]

    orders_with_qty = df_orders.merge(
        qualifying_orders,
        left_on="o_orderkey",
        right_on="l_orderkey",
        how="inner",
    )

    joined = orders_with_qty.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    result = joined[
        [
            "c_name",
            "c_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
            "quantity_sum",
        ]
    ].rename(columns={"quantity_sum": "sum(l_quantity)"})

    top_partials = result.map_partitions(
        _process_partition_topk,
        limit,
        meta=meta_out,
    )

    candidates = top_partials.compute()
    if candidates.shape[0] == 0:
        return candidates

    return (
        candidates.sort_values(
            ["o_totalprice", "o_orderdate"],
            ascending=[False, True],
        )
        .head(limit)
        .reset_index(drop=True)
    )
