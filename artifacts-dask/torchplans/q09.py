import torch
import cudf
import dask_cudf
import cupy as cp


def _torch_to_cudf_series(tensor: torch.Tensor) -> cudf.Series:
    arr = cp.from_dlpack(tensor.detach().contiguous())
    return cudf.Series(arr)


def _query_core_agg(
    s_nationkey: torch.Tensor,
    o_year: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if s_nationkey.numel() == 0:
        return (
            torch.empty((0,), dtype=torch.int64, device=s_nationkey.device),
            torch.empty((0,), dtype=torch.int32, device=s_nationkey.device),
            torch.empty((0,), dtype=torch.float64, device=s_nationkey.device),
        )

    amount = (l_extendedprice * (1.0 - l_discount)) - (ps_supplycost * l_quantity)

    group_pairs = torch.stack(
        (s_nationkey.to(torch.int64), o_year.to(torch.int64)),
        dim=1,
    )
    keys, inverse = torch.unique(group_pairs, dim=0, return_inverse=True)

    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=amount.device)
    sums.scatter_add_(0, inverse, amount.to(torch.float64))

    return keys[:, 0].to(torch.int64), keys[:, 1].to(torch.int32), sums


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    o_year = df_part["o_orderdate"].dt.year.astype("int32")

    nationkey_t, year_t, sum_t = _query_core_agg(
        torch.as_tensor(df_part["s_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(o_year.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
    )

    return cudf.DataFrame(
        {
            "nationkey": _torch_to_cudf_series(nationkey_t),
            "o_year": _torch_to_cudf_series(year_t),
            "amount_sum": _torch_to_cudf_series(sum_t),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    p_name_substr: str = "green",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            nation,
            o_year,
            sum(amount) AS sum_profit
        FROM (
            SELECT
                n_name AS nation,
                extract(year FROM o_orderdate) AS o_year,
                l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
            FROM
                part,
                supplier,
                lineitem,
                partsupp,
                orders,
                nation
            WHERE
                s_suppkey = l_suppkey
                AND ps_suppkey = l_suppkey
                AND ps_partkey = l_partkey
                AND p_partkey = l_partkey
                AND o_orderkey = l_orderkey
                AND s_nationkey = n_nationkey
                AND p_name LIKE '%green%'
        ) AS profit
        GROUP BY
            nation,
            o_year
        ORDER BY
            nation,
            o_year DESC;

    Description:
        Lazily filters parts by the SQL LIKE substring, performs the required dask-cuDF joins,
        then uses Torch per partition to compute profit amounts and local grouped sums by
        supplier nation key and order year. dask-cuDF performs the final grouped reduction,
        joins nation names, materializes the small result, and applies SQL ordering.

    Params:
        p_name_substr (str): substring for p_name LIKE '%green%'.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    df_part = df_part[
        df_part["p_name"].str.contains(p_name_substr, regex=False)
    ][["p_partkey"]]

    df_lineitem = df_lineitem[
        [
            "l_orderkey",
            "l_partkey",
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
        ]
    ]

    df_partsupp = df_partsupp[
        [
            "ps_partkey",
            "ps_suppkey",
            "ps_supplycost",
        ]
    ]

    df_supplier = df_supplier[
        [
            "s_suppkey",
            "s_nationkey",
        ]
    ]

    df_orders = df_orders[
        [
            "o_orderkey",
            "o_orderdate",
        ]
    ]

    joined = df_lineitem.merge(
        df_part,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )

    joined = joined.merge(
        df_partsupp,
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )

    joined = joined.merge(
        df_supplier,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )

    joined = joined.merge(
        df_orders,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    joined = joined[
        [
            "s_nationkey",
            "o_orderdate",
            "l_extendedprice",
            "l_discount",
            "ps_supplycost",
            "l_quantity",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "nationkey": cudf.Series(dtype="int64"),
            "o_year": cudf.Series(dtype="int32"),
            "amount_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        meta=meta,
    )

    reduced = (
        partials.groupby(["nationkey", "o_year"])["amount_sum"]
        .sum()
        .reset_index()
        .rename(columns={"amount_sum": "sum_profit"})
    )

    df_nation = df_nation[["n_nationkey", "n_name"]]

    result_ddf = reduced.merge(
        df_nation,
        left_on="nationkey",
        right_on="n_nationkey",
        how="inner",
    )[["n_name", "o_year", "sum_profit"]]

    result = result_ddf.compute()
    result = result.rename(columns={"n_name": "nation"})
    result = result.sort_values(
        ["nation", "o_year"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return result
