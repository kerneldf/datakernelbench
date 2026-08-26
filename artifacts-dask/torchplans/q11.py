import torch
import cudf
import dask_cudf


def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    extended_value = ps_supplycost * ps_availqty.to(torch.float64)

    keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=extended_value.device)
    sums.scatter_add_(0, inverse, extended_value)

    return keys, sums


def _process_partition(df_part: cudf.DataFrame) -> cudf.DataFrame:
    keys, sums = _query_core(
        torch.as_tensor(df_part["ps_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["ps_availqty"].to_cupy(), dtype=torch.float64),
    )

    return cudf.DataFrame(
        {
            "ps_partkey": cudf.Series(keys),
            "value": cudf.Series(sums),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001000000,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            ps_partkey,
            sum(ps_supplycost * ps_availqty) AS value
        FROM
            partsupp,
            supplier,
            nation
        WHERE
            ps_suppkey = s_suppkey
            AND s_nationkey = n_nationkey
            AND n_name = 'GERMANY'
        GROUP BY
            ps_partkey
        HAVING
            sum(ps_supplycost * ps_availqty) > (
                SELECT
                    sum(ps_supplycost * ps_availqty) * 0.0001000000
                FROM
                    partsupp,
                    supplier,
                    nation
                WHERE
                    ps_suppkey = s_suppkey
                    AND s_nationkey = n_nationkey
                    AND n_name = 'GERMANY'
            )
        ORDER BY
            value DESC;

    Description:
        Implements TPC-H Q11-style important stock identification. The nation table is filtered
        lazily to the requested nation, joined lazily with supplier, then joined lazily with
        partsupp. Torch computes partition-local grouped sums of
        ps_supplycost * ps_availqty by ps_partkey. Dask-cuDF performs the global grouped reduce.
        The HAVING threshold is derived from the global total, which is equivalent to the scalar
        subquery result, and the final materialized cuDF DataFrame is filtered and sorted.

    Params:
        nation_name (str): nation name literal used by n_name predicate.
        threshold_fraction (float): scalar multiplier used by the HAVING subquery threshold.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    df_nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]

    df_supplier_filtered = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        df_nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )[["s_suppkey"]]

    joined = df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"]].merge(
        df_supplier_filtered,
        left_on="ps_suppkey",
        right_on="s_suppkey",
        how="inner",
    )[["ps_partkey", "ps_supplycost", "ps_availqty"]]

    meta = cudf.DataFrame(
        {
            "ps_partkey": cudf.Series([], dtype="int64"),
            "value": cudf.Series([], dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition,
        meta=meta,
    )

    grouped = partials.groupby("ps_partkey")["value"].sum().compute()

    if grouped.shape[0] == 0:
        return cudf.DataFrame(
            {
                "ps_partkey": cudf.Series([], dtype="int64"),
                "value": cudf.Series([], dtype="float64"),
            }
        )

    result = grouped.reset_index()
    result = result.rename(columns={"value": "value"})

    total_value = float(result["value"].sum())
    threshold = total_value * threshold_fraction

    result = result[result["value"] > threshold]
    result = result.sort_values("value", ascending=False).reset_index(drop=True)

    return result
