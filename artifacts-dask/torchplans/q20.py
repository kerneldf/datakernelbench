import torch
import cudf
import dask_cudf
import pandas as pd
import cupy as cp


def _tensor_to_cudf_series(tensor: torch.Tensor) -> cudf.Series:
    tensor_contig = tensor.detach().contiguous()
    cupy_arr = cp.from_dlpack(tensor_contig)
    return cudf.Series(cupy_arr)


def _query_core_agg(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_shipday: torch.Tensor,
    l_quantity: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    keep = (l_shipday >= start_day) & (l_shipday < end_day)

    part_k = l_partkey[keep]
    supp_k = l_suppkey[keep]
    qty = l_quantity[keep]

    if part_k.numel() == 0:
        empty_qty = torch.empty((0,), dtype=torch.float64, device=l_quantity.device)
        return part_k, supp_k, empty_qty

    pairs = torch.stack((part_k, supp_k), dim=1)
    keys, inverse = torch.unique(pairs, dim=0, return_inverse=True)

    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=l_quantity.device)
    sums.scatter_add_(0, inverse, qty.to(torch.float64))

    return keys[:, 0], keys[:, 1], sums


def _process_partition_agg(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    partkey, suppkey, qty_sum = _query_core_agg(
        torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "l_partkey": _tensor_to_cudf_series(partkey),
            "l_suppkey": _tensor_to_cudf_series(suppkey),
            "qty_sum": _tensor_to_cudf_series(qty_sum),
        }
    )


def _query_core_main(
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    qty_sum: torch.Tensor,
    threshold_factor: float,
) -> torch.Tensor:
    keep = ps_availqty.to(torch.float64) > (threshold_factor * qty_sum.to(torch.float64))
    return torch.unique(ps_suppkey[keep])


def _process_partition_main(
    df_part: cudf.DataFrame,
    threshold_factor: float,
) -> cudf.DataFrame:
    suppkeys = _query_core_main(
        torch.as_tensor(df_part["ps_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["ps_availqty"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["qty_sum"].to_cupy(), dtype=torch.float64),
        threshold_factor,
    )

    return cudf.DataFrame({"s_suppkey": _tensor_to_cudf_series(suppkeys)})


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    part_name_prefix: str = "forest",
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
    threshold_factor: float = 0.5,
    nation_name: str = "CANADA",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_name,
            s_address
        FROM
            supplier,
            nation
        WHERE
            s_suppkey IN (
                SELECT
                    ps_suppkey
                FROM
                    partsupp
                WHERE
                    ps_partkey IN (
                        SELECT
                            p_partkey
                        FROM
                            part
                        WHERE
                            p_name LIKE 'forest%')
                    AND ps_availqty > (
                        SELECT
                            0.5 * sum(l_quantity)
                        FROM
                            lineitem
                        WHERE
                            l_partkey = ps_partkey
                            AND l_suppkey = ps_suppkey
                            AND l_shipdate >= CAST('1994-01-01' AS date)
                            AND l_shipdate < CAST('1995-01-01' AS date)))
            AND s_nationkey = n_nationkey
            AND n_name = 'CANADA'
        ORDER BY
            s_name;

    Description:
        Filters part rows matching p_name LIKE 'forest%', restricts lineitem and
        partsupp to those parts with lazy dask-cuDF joins, computes partition-local
        Torch sums of lineitem quantity by (partkey, suppkey) over the date range,
        globally reduces those partial sums with dask-cuDF, applies the partsupp
        availability threshold in Torch, then joins eligible supplier keys with
        Canadian suppliers and returns s_name/s_address ordered by s_name.

    Params:
        part_name_prefix (str): Prefix used for p_name LIKE '<prefix>%'.
        start_date (str): Inclusive lower bound for l_shipdate.
        end_date (str): Exclusive upper bound for l_shipdate.
        threshold_factor (float): Multiplier applied to SUM(l_quantity).
        nation_name (str): Nation name filter.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    df_forest_parts = df_part[df_part["p_name"].str.startswith(part_name_prefix)][
        ["p_partkey"]
    ].drop_duplicates(subset=["p_partkey"])

    df_forest_parts_for_lineitem = df_forest_parts.rename(
        columns={"p_partkey": "l_partkey"}
    )

    df_lineitem_forest = df_lineitem[
        ["l_partkey", "l_suppkey", "l_shipdate", "l_quantity"]
    ].merge(
        df_forest_parts_for_lineitem,
        on="l_partkey",
        how="inner",
    )

    meta_qty = cudf.DataFrame(
        {
            "l_partkey": cudf.Series(dtype="int64"),
            "l_suppkey": cudf.Series(dtype="int64"),
            "qty_sum": cudf.Series(dtype="float64"),
        }
    )

    partial_qty = df_lineitem_forest.map_partitions(
        _process_partition_agg,
        start_day,
        end_day,
        meta=meta_qty,
    )

    df_qty_sum = (
        partial_qty.groupby(["l_partkey", "l_suppkey"])["qty_sum"]
        .sum()
        .reset_index()
    )

    df_forest_parts_for_partsupp = df_forest_parts.rename(
        columns={"p_partkey": "ps_partkey"}
    )

    df_partsupp_forest = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_availqty"]
    ].merge(
        df_forest_parts_for_partsupp,
        on="ps_partkey",
        how="inner",
    )

    df_qty_sum_for_partsupp = df_qty_sum.rename(
        columns={
            "l_partkey": "ps_partkey",
            "l_suppkey": "ps_suppkey",
        }
    )

    df_partsupp_with_qty = df_partsupp_forest.merge(
        df_qty_sum_for_partsupp,
        on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )[["ps_suppkey", "ps_availqty", "qty_sum"]]

    meta_supp = cudf.DataFrame({"s_suppkey": cudf.Series(dtype="int64")})

    eligible_supp_partials = df_partsupp_with_qty.map_partitions(
        _process_partition_main,
        threshold_factor,
        meta=meta_supp,
    )

    df_eligible_supplier = eligible_supp_partials.drop_duplicates(
        subset=["s_suppkey"]
    )

    df_nation_canada = df_nation[df_nation["n_name"] == nation_name][
        ["n_nationkey"]
    ]

    df_supplier_canada = df_supplier[
        ["s_suppkey", "s_name", "s_address", "s_nationkey"]
    ].merge(
        df_nation_canada,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )

    df_result = df_supplier_canada.merge(
        df_eligible_supplier,
        on="s_suppkey",
        how="inner",
    )[["s_name", "s_address"]]

    out = df_result.compute()
    out = out.sort_values("s_name").reset_index(drop=True)
    return out
