import torch
import cudf
import dask_cudf


def _epoch_day_to_year(epoch_day: torch.Tensor) -> torch.Tensor:
    """
    GPU tensor helper matching the reference year extraction semantics.

    This function is kept for the public tensor core API.  The dask partition path
    below computes the same year directly with cuDF datetime extraction to avoid
    materializing epoch-day tensors and launching the full Gregorian conversion on
    the timed query path.
    """
    z = epoch_day.to(torch.int64) + 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    month = mp + 3 - 12 * (mp // 10)
    year = y + (month <= 2).to(torch.int64)
    return year.to(torch.int32)


def _query_core_agg(
    order_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Public GPU tensor core with the same signature and return layout as reference.

    It runs only on CUDA tensors: year extraction from int32 epoch days and the Q9
    profit expression.  The partition wrapper uses an equivalent cuDF projection for
    lower overhead in the dask hot path, but direct tensor-level calls preserve the
    original semantics.
    """
    o_year = _epoch_day_to_year(order_day)
    price_after_discount = torch.addcmul(
        l_extendedprice,
        l_extendedprice,
        l_discount,
        value=-1.0,
    )
    amount = torch.addcmul(
        price_after_discount,
        ps_supplycost,
        l_quantity,
        value=-1.0,
    )
    return o_year, amount


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Per-partition eager cuDF projection and local aggregation.

    Dask-cuDF supplies one joined partition.  This wrapper keeps the work on GPU and
    avoids Python/Torch conversion overhead by computing `o_year` from the datetime
    column and the float64 profit expression directly as cuDF column operations,
    then performs the small local groupby on `(nation, o_year)`.
    """
    if df_part.shape[0] == 0:
        return cudf.DataFrame(
            {
                "nation": cudf.Series(dtype="object"),
                "o_year": cudf.Series(dtype="int32"),
                "sum_profit": cudf.Series(dtype="float64"),
            }
        )

    local = cudf.DataFrame(
        {
            "nation": df_part["n_name"],
            "o_year": df_part["o_orderdate"].dt.year.astype("int32"),
            "amount": (
                df_part["l_extendedprice"] * (1.0 - df_part["l_discount"])
                - df_part["ps_supplycost"] * df_part["l_quantity"]
            ),
        }
    )

    out = (
        local.groupby(["nation", "o_year"], as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "sum_profit"})
    )
    return out


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    part_name_substr: str = "green",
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
                AND p_name LIKE '%green%') AS profit
        GROUP BY
            nation,
            o_year
        ORDER BY
            nation,
            o_year DESC;

    Description:
        Implements TPC-H style profit aggregation. The part table is filtered lazily
        using the LIKE substring predicate and joins are performed as lazy dask-cuDF
        merges with pruned columns.  Each joined partition performs the year/profit
        projection and local groupby on GPU; the materialized partial result is tiny
        and is reduced once with cuDF, avoiding an extra dask shuffle/reduction stage
        for the final small aggregation.

    Params:
        part_name_substr (str): substring literal from p_name LIKE '%green%'.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    df_part_filtered = df_part[
        df_part["p_name"].str.contains(part_name_substr, regex=False)
    ][["p_partkey"]]

    df_lineitem_pruned = df_lineitem[
        [
            "l_orderkey",
            "l_partkey",
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
        ]
    ]

    df_partsupp_pruned = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    ]

    df_orders_pruned = df_orders[
        ["o_orderkey", "o_orderdate"]
    ]

    df_supplier_pruned = df_supplier[
        ["s_suppkey", "s_nationkey"]
    ]

    df_nation_pruned = df_nation[
        ["n_nationkey", "n_name"]
    ]

    joined = df_lineitem_pruned.merge(
        df_part_filtered,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )

    joined = joined.merge(
        df_partsupp_pruned,
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )

    joined = joined.merge(
        df_orders_pruned,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    joined = joined.merge(
        df_supplier_pruned,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )

    joined = joined.merge(
        df_nation_pruned,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )[
        [
            "n_name",
            "o_orderdate",
            "l_extendedprice",
            "l_discount",
            "ps_supplycost",
            "l_quantity",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "nation": cudf.Series(dtype="object"),
            "o_year": cudf.Series(dtype="int32"),
            "sum_profit": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        meta=meta,
    ).compute()

    if partials.shape[0] == 0:
        out = cudf.DataFrame(
            {
                "nation": cudf.Series(dtype="object"),
                "o_year": cudf.Series(dtype="int32"),
                "sum_profit": cudf.Series(dtype="float64"),
            }
        )
    else:
        out = partials.groupby(["nation", "o_year"], as_index=False)["sum_profit"].sum()

    out = out.sort_values(
        ["nation", "o_year"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return out

