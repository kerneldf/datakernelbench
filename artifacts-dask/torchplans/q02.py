import torch
import cudf
import dask_cudf


def _query_core_min(
    p_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if p_partkey.numel() == 0:
        return p_partkey, ps_supplycost

    keys, inverse = torch.unique(p_partkey, return_inverse=True)
    mins = torch.full(
        (keys.shape[0],),
        float("inf"),
        dtype=torch.float64,
        device=ps_supplycost.device,
    )
    mins.scatter_reduce_(0, inverse, ps_supplycost, reduce="amin", include_self=True)
    return keys, mins


def _process_partition_min(df_part: cudf.DataFrame) -> cudf.DataFrame:
    keys, mins = _query_core_min(
        torch.as_tensor(df_part["p_partkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["ps_supplycost"].to_cupy(), dtype=torch.float64),
    )
    return cudf.DataFrame(
        {
            "p_partkey": cudf.Series(keys),
            "min_supplycost": cudf.Series(mins),
        }
    )


def _query_core_filter(
    ps_supplycost: torch.Tensor,
    min_supplycost: torch.Tensor,
) -> torch.Tensor:
    return ps_supplycost == min_supplycost


def _process_partition_filter(df_part: cudf.DataFrame) -> cudf.DataFrame:
    if df_part.shape[0] == 0:
        return cudf.DataFrame(
            {
                "s_acctbal": cudf.Series(dtype="float64"),
                "s_name": cudf.Series(dtype="object"),
                "n_name": cudf.Series(dtype="object"),
                "p_partkey": cudf.Series(dtype="int64"),
                "p_mfgr": cudf.Series(dtype="object"),
                "s_address": cudf.Series(dtype="object"),
                "s_phone": cudf.Series(dtype="object"),
                "s_comment": cudf.Series(dtype="object"),
            }
        )

    df_work = df_part.reset_index(drop=True)

    keep_t = _query_core_filter(
        torch.as_tensor(df_work["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["min_supplycost"].to_cupy(), dtype=torch.float64),
    )

    out = df_work[cudf.Series(keep_t)]
    return out[
        [
            "s_acctbal",
            "s_name",
            "n_name",
            "p_partkey",
            "p_mfgr",
            "s_address",
            "s_phone",
            "s_comment",
        ]
    ]


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    p_size: int = 15,
    p_type_suffix: str = "BRASS",
    r_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_acctbal,
            s_name,
            n_name,
            p_partkey,
            p_mfgr,
            s_address,
            s_phone,
            s_comment
        FROM
            part,
            supplier,
            partsupp,
            nation,
            region
        WHERE
            p_partkey = ps_partkey
            AND s_suppkey = ps_suppkey
            AND p_size = 15
            AND p_type LIKE '%BRASS'
            AND s_nationkey = n_nationkey
            AND n_regionkey = r_regionkey
            AND r_name = 'EUROPE'
            AND ps_supplycost = (
                SELECT
                    min(ps_supplycost)
                FROM
                    partsupp,
                    supplier,
                    nation,
                    region
                WHERE
                    p_partkey = ps_partkey
                    AND s_suppkey = ps_suppkey
                    AND s_nationkey = n_nationkey
                    AND n_regionkey = r_regionkey
                    AND r_name = 'EUROPE')
        ORDER BY
            s_acctbal DESC,
            n_name,
            s_name,
            p_partkey
        LIMIT 100;

    Description:
        Implements the correlated minimum-supply-cost query by first filtering candidate
        parts and European suppliers with lazy dask-cuDF joins. Torch computes
        partition-local MIN(ps_supplycost) per p_partkey. Dask reduces those partial
        minima globally, joins the global minima back to candidate rows, and Torch
        filters rows whose ps_supplycost equals the global per-part minimum. The final
        qualifying rows are materialized, globally ordered, and limited.

    Params:
        p_size (int): required part size literal.
        p_type_suffix (str): suffix used for SQL LIKE '%BRASS'.
        r_name (str): region name literal.
        limit (int): final result row limit.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    df_part_filtered = df_part[
        (df_part["p_size"] == p_size) & (df_part["p_type"].str.endswith(p_type_suffix))
    ][["p_partkey", "p_mfgr"]]

    df_region_filtered = df_region[df_region["r_name"] == r_name][["r_regionkey"]]

    df_euro_nation = df_nation[["n_nationkey", "n_name", "n_regionkey"]].merge(
        df_region_filtered,
        left_on="n_regionkey",
        right_on="r_regionkey",
    )[["n_nationkey", "n_name"]]

    df_euro_supplier = df_supplier[
        [
            "s_suppkey",
            "s_name",
            "s_address",
            "s_nationkey",
            "s_phone",
            "s_acctbal",
            "s_comment",
        ]
    ].merge(
        df_euro_nation,
        left_on="s_nationkey",
        right_on="n_nationkey",
    )[
        [
            "s_suppkey",
            "s_name",
            "s_address",
            "s_phone",
            "s_acctbal",
            "s_comment",
            "n_name",
        ]
    ]

    df_candidates = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    ].merge(
        df_part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
    ).merge(
        df_euro_supplier,
        left_on="ps_suppkey",
        right_on="s_suppkey",
    )[
        [
            "p_partkey",
            "p_mfgr",
            "ps_supplycost",
            "s_acctbal",
            "s_name",
            "n_name",
            "s_address",
            "s_phone",
            "s_comment",
        ]
    ]

    min_meta = cudf.DataFrame(
        {
            "p_partkey": cudf.Series(dtype="int64"),
            "min_supplycost": cudf.Series(dtype="float64"),
        }
    )

    partial_mins = df_candidates[["p_partkey", "ps_supplycost"]].map_partitions(
        _process_partition_min,
        meta=min_meta,
    )

    global_mins = (
        partial_mins.groupby("p_partkey")["min_supplycost"]
        .min()
        .reset_index()
    )

    joined_with_min = df_candidates.merge(global_mins, on="p_partkey")

    out_meta = cudf.DataFrame(
        {
            "s_acctbal": cudf.Series(dtype="float64"),
            "s_name": cudf.Series(dtype="object"),
            "n_name": cudf.Series(dtype="object"),
            "p_partkey": cudf.Series(dtype="int64"),
            "p_mfgr": cudf.Series(dtype="object"),
            "s_address": cudf.Series(dtype="object"),
            "s_phone": cudf.Series(dtype="object"),
            "s_comment": cudf.Series(dtype="object"),
        }
    )

    filtered = joined_with_min.map_partitions(
        _process_partition_filter,
        meta=out_meta,
    )

    result = filtered.compute()

    if result.shape[0] == 0:
        return result

    result = result.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    )

    return result.head(limit).reset_index(drop=True)
