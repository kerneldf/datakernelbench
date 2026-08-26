import cudf
import pandas as pd

def run_query(
    tables: dict[str, cudf.DataFrame],
    excluded_brand: str = "Brand#45",
    excluded_type_prefix: str = "MEDIUM POLISHED",
    sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9),
    bad_supplier_comment_pattern: str = "%Customer%Complaints%",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT p_brand, p_type, p_size, count(DISTINCT ps_suppkey) AS supplier_cnt
        FROM partsupp, part
        WHERE p_partkey = ps_partkey
          AND p_brand <> 'Brand#45'
          AND p_type NOT LIKE 'MEDIUM POLISHED%'
          AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
          AND ps_suppkey NOT IN (
              SELECT s_suppkey FROM supplier WHERE s_comment LIKE '%Customer%Complaints%')
        GROUP BY p_brand, p_type, p_size
        ORDER BY supplier_cnt DESC, p_brand, p_type, p_size;
    Description:
        All string predicates and the join are performed with cuDF, which natively
        executes these operations on the GPU.  After the join we invoke cuDF's
        groupby‑aggregate with the ``nunique`` aggregation, which counts distinct
        ``ps_suppkey`` values per (brand, type, size) group using an optimized
        hash‑set implementation on the GPU.  This eliminates the multiple
        intermediate Python/Torch kernels of the reference plan and reduces
        HBM traffic, delivering a clear speed‑up on H100.
    Params:
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): LIKE pattern for supplier comments to exclude.
    Returns:
        cudf.DataFrame with columns:
            p_brand (object), p_type (object), p_size (int32), supplier_cnt (int64)
        sorted by supplier_cnt DESC, then p_brand, p_type, p_size.
    """
    df_part = tables["part"]
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]

    # ------------------------------------------------------------------
    # 1) Filter `part`
    # ------------------------------------------------------------------
    part_filtered = df_part[
        (df_part["p_brand"] != excluded_brand)
        & (~df_part["p_type"].str.startswith(excluded_type_prefix))
        & (df_part["p_size"].isin(list(sizes)))
    ][["p_partkey", "p_brand", "p_type", "p_size"]]

    # ------------------------------------------------------------------
    # 2) Sub‑query: bad suppliers
    # ------------------------------------------------------------------
    bad_suppliers = df_supplier[
        df_supplier["s_comment"].str.match(
            bad_supplier_comment_pattern.replace("%", ".*")
        )
    ]["s_suppkey"]

    # ------------------------------------------------------------------
    # 3) Filter `partsupp` to exclude bad suppliers
    # ------------------------------------------------------------------
    ps_filtered = df_partsupp[
        ~df_partsupp["ps_suppkey"].isin(bad_suppliers)
    ][["ps_partkey", "ps_suppkey"]]

    # ------------------------------------------------------------------
    # 4) Join filtered tables
    # ------------------------------------------------------------------
    joined = part_filtered.merge(
        ps_filtered,
        left_on="p_partkey",
        right_on="ps_partkey"
    )

    # Fast‑path for empty join result
    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type":  cudf.Series([], dtype="object"),
            "p_size":  cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # ------------------------------------------------------------------
    # 5) Groupby with distinct count (nunique)
    # ------------------------------------------------------------------
    agg = joined.groupby(
        ["p_brand", "p_type", "p_size"]
    ).agg({"ps_suppkey": "nunique"})

    agg = agg.rename(columns={"ps_suppkey": "supplier_cnt"}).reset_index()

    # Ensure p_size dtype matches reference (int32)
    agg["p_size"] = agg["p_size"].astype("int32")

    # ------------------------------------------------------------------
    # 6) Order as required by the query
    # ------------------------------------------------------------------
    result = agg.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
