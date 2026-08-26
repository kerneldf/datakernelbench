import cupy as cp
import torch
import cudf
import dask_cudf


def _tensor_to_cudf_series(t: torch.Tensor) -> cudf.Series:
    arr = cp.from_dlpack(t.detach().contiguous())
    return cudf.Series(arr)


def _query_core_order_stats(
    l_orderkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    receipt_day: torch.Tensor,
    commit_day: torch.Tensor,
    supp_hi: int,
    supp_lo: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    order_keys, inverse = torch.unique(l_orderkey.to(torch.int64), return_inverse=True)
    n_keys = order_keys.shape[0]

    supp = l_suppkey.to(torch.int64)

    min_supp = torch.full(
        (n_keys,),
        int(supp_hi),
        dtype=torch.int64,
        device=l_orderkey.device,
    )
    max_supp = torch.full(
        (n_keys,),
        int(supp_lo),
        dtype=torch.int64,
        device=l_orderkey.device,
    )
    min_late_supp = torch.full(
        (n_keys,),
        int(supp_hi),
        dtype=torch.int64,
        device=l_orderkey.device,
    )
    max_late_supp = torch.full(
        (n_keys,),
        int(supp_lo),
        dtype=torch.int64,
        device=l_orderkey.device,
    )

    min_supp.scatter_reduce_(0, inverse, supp, reduce="amin", include_self=True)
    max_supp.scatter_reduce_(0, inverse, supp, reduce="amax", include_self=True)

    is_late = receipt_day > commit_day
    late_min_values = torch.where(
        is_late,
        supp,
        torch.full_like(supp, int(supp_hi)),
    )
    late_max_values = torch.where(
        is_late,
        supp,
        torch.full_like(supp, int(supp_lo)),
    )

    min_late_supp.scatter_reduce_(
        0,
        inverse,
        late_min_values,
        reduce="amin",
        include_self=True,
    )
    max_late_supp.scatter_reduce_(
        0,
        inverse,
        late_max_values,
        reduce="amax",
        include_self=True,
    )

    return order_keys, min_supp, max_supp, min_late_supp, max_late_supp


def _process_partition_order_stats(
    df_part: cudf.DataFrame,
    supp_hi: int,
    supp_lo: int,
) -> cudf.DataFrame:
    receipt_day = (df_part["l_receiptdate"].astype("int64") // 86400).astype("int32")
    commit_day = (df_part["l_commitdate"].astype("int64") // 86400).astype("int32")

    order_keys, min_supp, max_supp, min_late_supp, max_late_supp = (
        _query_core_order_stats(
            torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
            torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
            torch.as_tensor(receipt_day.to_cupy(), dtype=torch.int32),
            torch.as_tensor(commit_day.to_cupy(), dtype=torch.int32),
            supp_hi,
            supp_lo,
        )
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _tensor_to_cudf_series(order_keys),
            "min_supp": _tensor_to_cudf_series(min_supp),
            "max_supp": _tensor_to_cudf_series(max_supp),
            "min_late_supp": _tensor_to_cudf_series(min_late_supp),
            "max_late_supp": _tensor_to_cudf_series(max_late_supp),
        }
    )


def _query_core_count(
    s_suppkey: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys, inverse = torch.unique(s_suppkey.to(torch.int64), return_inverse=True)

    counts = torch.zeros(
        keys.shape[0],
        dtype=torch.int64,
        device=s_suppkey.device,
    )
    ones = torch.ones(
        s_suppkey.shape[0],
        dtype=torch.int64,
        device=s_suppkey.device,
    )
    counts.scatter_add_(0, inverse, ones)

    return keys, counts


def _process_partition_count(df_part: cudf.DataFrame) -> cudf.DataFrame:
    supp_keys, counts = _query_core_count(
        torch.as_tensor(df_part["s_suppkey"].to_cupy(), dtype=torch.int64),
    )

    return cudf.DataFrame(
        {
            "s_suppkey": _tensor_to_cudf_series(supp_keys),
            "numwait_partial": _tensor_to_cudf_series(counts),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    order_status: str = "F",
    limit_count: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_name,
            count(*) AS numwait
        FROM
            supplier,
            lineitem l1,
            orders,
            nation
        WHERE
            s_suppkey = l1.l_suppkey
            AND o_orderkey = l1.l_orderkey
            AND o_orderstatus = 'F'
            AND l1.l_receiptdate > l1.l_commitdate
            AND EXISTS (
                SELECT *
                FROM lineitem l2
                WHERE l2.l_orderkey = l1.l_orderkey
                  AND l2.l_suppkey <> l1.l_suppkey)
            AND NOT EXISTS (
                SELECT *
                FROM lineitem l3
                WHERE l3.l_orderkey = l1.l_orderkey
                  AND l3.l_suppkey <> l1.l_suppkey
                  AND l3.l_receiptdate > l3.l_commitdate)
            AND s_nationkey = n_nationkey
            AND n_name = 'SAUDI ARABIA'
        GROUP BY
            s_name
        ORDER BY
            numwait DESC,
            s_name
        LIMIT 100;

    Description:
        Memory-reduced TPC-H Q21 plan. Instead of building per-(order, supplier) statistics
        for all lineitems, the first Torch stage computes only per-order min/max supplier
        and per-order min/max late supplier. These compact order statistics encode both
        EXISTS and NOT EXISTS predicates: an order must have more than one distinct supplier,
        and exactly one distinct late supplier. The final stage rescans only late lineitems,
        joins eligible final orders and Saudi suppliers lazily, then counts matching supplier
        rows with Torch partition-local aggregation and a small global Dask-cuDF reduce.

    Params:
        nation_name (str): nation-name filter literal, default 'SAUDI ARABIA'.
        order_status (str): order-status filter literal, default 'F'.
        limit_count (int): final LIMIT literal, default 100.
    """
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    supp_hi = 9223372036854775807
    supp_lo = -1

    meta_order_stats = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "min_supp": cudf.Series(dtype="int64"),
            "max_supp": cudf.Series(dtype="int64"),
            "min_late_supp": cudf.Series(dtype="int64"),
            "max_late_supp": cudf.Series(dtype="int64"),
        }
    )

    local_order_stats = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]
    ].map_partitions(
        _process_partition_order_stats,
        supp_hi,
        supp_lo,
        meta=meta_order_stats,
    )

    order_stats = (
        local_order_stats.groupby("l_orderkey")
        .agg(
            {
                "min_supp": "min",
                "max_supp": "max",
                "min_late_supp": "min",
                "max_late_supp": "max",
            }
        )
        .reset_index()
    )

    eligible_orders = order_stats[
        (order_stats["min_supp"] != order_stats["max_supp"])
        & (order_stats["min_late_supp"] != supp_hi)
        & (order_stats["min_late_supp"] == order_stats["max_late_supp"])
    ][["l_orderkey", "min_late_supp"]].rename(
        columns={"min_late_supp": "only_late_suppkey"}
    )

    df_orders_final = df_orders[df_orders["o_orderstatus"] == order_status][
        ["o_orderkey"]
    ]

    eligible_orders = eligible_orders.merge(
        df_orders_final,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )[["l_orderkey", "only_late_suppkey"]]

    df_nation_target = df_nation[df_nation["n_name"] == nation_name][
        ["n_nationkey"]
    ]

    df_supplier_target = df_supplier.merge(
        df_nation_target,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )[["s_suppkey", "s_name"]]

    late_lineitem = df_lineitem[
        df_lineitem["l_receiptdate"] > df_lineitem["l_commitdate"]
    ][["l_orderkey", "l_suppkey"]]

    candidate_late = late_lineitem.merge(
        eligible_orders,
        on="l_orderkey",
        how="inner",
    )

    candidate_late = candidate_late[
        candidate_late["l_suppkey"] == candidate_late["only_late_suppkey"]
    ][["l_orderkey", "l_suppkey"]]

    joined = candidate_late.merge(
        df_supplier_target[["s_suppkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )[["s_suppkey"]]

    meta_counts = cudf.DataFrame(
        {
            "s_suppkey": cudf.Series(dtype="int64"),
            "numwait_partial": cudf.Series(dtype="int64"),
        }
    )

    count_partials = joined.map_partitions(
        _process_partition_count,
        meta=meta_counts,
    )

    supplier_counts = (
        count_partials.groupby("s_suppkey")["numwait_partial"]
        .sum()
        .reset_index()
        .rename(columns={"numwait_partial": "numwait"})
    )

    result_ddf = supplier_counts.merge(
        df_supplier_target,
        on="s_suppkey",
        how="inner",
    )[["s_name", "numwait"]]

    result_ddf = (
        result_ddf.groupby("s_name")["numwait"]
        .sum()
        .reset_index()
    )

    result = result_ddf.compute()
    result = result.sort_values(
        by=["numwait", "s_name"],
        ascending=[False, True],
    ).head(int(limit_count))

    return result.reset_index(drop=True)
