import re
import torch
import cudf
import dask_cudf


def _query_core_agg(
    p_brand_code: torch.Tensor,
    p_type_code: torch.Tensor,
    p_size: torch.Tensor,
    ps_suppkey: torch.Tensor,
) -> torch.Tensor:
    n_rows = p_size.shape[0]
    if n_rows == 0:
        return torch.empty((0,), dtype=torch.bool, device=p_size.device)

    rows = torch.stack(
        (
            p_brand_code.to(torch.int64),
            p_type_code.to(torch.int64),
            p_size.to(torch.int64),
            ps_suppkey.to(torch.int64),
        ),
        dim=1,
    )

    unique_rows, inverse = torch.unique(rows, dim=0, return_inverse=True)

    row_idx = torch.arange(n_rows, dtype=torch.int64, device=p_size.device)
    first_idx = torch.full(
        (unique_rows.shape[0],),
        n_rows,
        dtype=torch.int64,
        device=p_size.device,
    )
    first_idx.scatter_reduce_(0, inverse, row_idx, reduce="amin", include_self=True)

    keep = torch.zeros((n_rows,), dtype=torch.bool, device=p_size.device)
    keep[first_idx] = True
    return keep


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    if df_part.shape[0] == 0:
        return cudf.DataFrame(
            {
                "p_brand": cudf.Series(dtype="object"),
                "p_type": cudf.Series(dtype="object"),
                "p_size": cudf.Series(dtype="int64"),
                "ps_suppkey": cudf.Series(dtype="int64"),
            }
        )

    df_work = df_part.reset_index(drop=True)

    p_brand_code = df_work["p_brand"].astype("category").cat.codes.astype("int32")
    p_type_code = df_work["p_type"].astype("category").cat.codes.astype("int32")

    keep_t = _query_core_agg(
        torch.as_tensor(p_brand_code.to_cupy(), dtype=torch.int32),
        torch.as_tensor(p_type_code.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_work["p_size"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_work["ps_suppkey"].to_cupy(), dtype=torch.int64),
    )

    keep_s = cudf.Series(keep_t)
    out = df_work[keep_s][["p_brand", "p_type", "p_size", "ps_suppkey"]]
    return out.reset_index(drop=True)


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_like: str = "MEDIUM POLISHED%",
    size_values: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    bad_comment_first: str = "Customer",
    bad_comment_second: str = "Complaints",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            p_brand,
            p_type,
            p_size,
            count(DISTINCT ps_suppkey) AS supplier_cnt
        FROM
            partsupp,
            part
        WHERE
            p_partkey = ps_partkey
            AND p_brand <> 'Brand#45'
            AND p_type NOT LIKE 'MEDIUM POLISHED%'
            AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
            AND ps_suppkey NOT IN (
                SELECT
                    s_suppkey
                FROM
                    supplier
                WHERE
                    s_comment LIKE '%Customer%Complaints%')
        GROUP BY
            p_brand,
            p_type,
            p_size
        ORDER BY
            supplier_cnt DESC,
            p_brand,
            p_type,
            p_size;

    Description:
        Implements TPC-H Q16-style supplier counting. The supplier anti-list is
        computed once from the small supplier table. The part table is filtered
        lazily in dask-cuDF, partsupp is anti-filtered lazily, and the join is
        performed lazily. Each joined partition is reduced in Torch to local
        distinct tuples of (p_brand, p_type, p_size, ps_suppkey). A global
        dask-cuDF drop_duplicates plus groupby count finishes the DISTINCT
        supplier count, followed by a final materialized cuDF sort.

    Params:
        excluded_brand (str): brand excluded by p_brand <> literal.
        excluded_type_like (str): prefix LIKE pattern excluded from p_type.
        size_values (tuple[int, ...]): allowed p_size values.
        bad_comment_first (str): first ordered token in supplier complaint LIKE.
        bad_comment_second (str): second ordered token in supplier complaint LIKE.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    bad_comment_pattern = (
        re.escape(bad_comment_first) + ".*" + re.escape(bad_comment_second)
    )

    bad_suppkeys = (
        df_supplier[
            df_supplier["s_comment"].str.contains(bad_comment_pattern, regex=True)
        ][["s_suppkey"]]
        .compute()["s_suppkey"]
        .to_pandas()
        .tolist()
    )

    type_prefix = (
        excluded_type_like[:-1]
        if excluded_type_like.endswith("%")
        else excluded_type_like
    )

    df_part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(type_prefix))
        & (df_part["p_size"].isin(list(size_values)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    df_part_filtered = df_part_filtered.assign(
        p_partkey=df_part_filtered["p_partkey"].astype("int64"),
        p_size=df_part_filtered["p_size"].astype("int64"),
    )

    df_partsupp_filtered = df_partsupp[["ps_partkey", "ps_suppkey"]]
    df_partsupp_filtered = df_partsupp_filtered.assign(
        ps_partkey=df_partsupp_filtered["ps_partkey"].astype("int64"),
        ps_suppkey=df_partsupp_filtered["ps_suppkey"].astype("int64"),
    )

    if len(bad_suppkeys) > 0:
        df_partsupp_filtered = df_partsupp_filtered[
            ~df_partsupp_filtered["ps_suppkey"].isin(bad_suppkeys)
        ]

    joined = df_partsupp_filtered.merge(
        df_part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["p_brand", "p_type", "p_size", "ps_suppkey"]]

    meta = cudf.DataFrame(
        {
            "p_brand": cudf.Series(dtype="object"),
            "p_type": cudf.Series(dtype="object"),
            "p_size": cudf.Series(dtype="int64"),
            "ps_suppkey": cudf.Series(dtype="int64"),
        }
    )

    local_unique = joined.map_partitions(
        _process_partition_agg,
        meta=meta,
    )

    global_unique = local_unique.drop_duplicates(
        subset=["p_brand", "p_type", "p_size", "ps_suppkey"]
    )

    grouped = (
        global_unique.groupby(["p_brand", "p_type", "p_size"])["ps_suppkey"]
        .count()
        .reset_index()
        .rename(columns={"ps_suppkey": "supplier_cnt"})
    )

    out = grouped.compute()

    if out.shape[0] == 0:
        return cudf.DataFrame(
            {
                "p_brand": cudf.Series(dtype="object"),
                "p_type": cudf.Series(dtype="object"),
                "p_size": cudf.Series(dtype="int64"),
                "supplier_cnt": cudf.Series(dtype="int64"),
            }
        )

    out = out[["p_brand", "p_type", "p_size", "supplier_cnt"]]
    out = out.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    )
    return out.reset_index(drop=True)
