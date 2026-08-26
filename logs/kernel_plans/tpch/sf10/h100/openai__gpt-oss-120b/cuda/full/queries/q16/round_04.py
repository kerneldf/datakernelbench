import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    group_ids: torch.Tensor,
    supp_ids: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Count distinct ps_suppkey per group using a fully‑GPU pipeline.
    Parameters
    ----------
    group_ids : torch.Tensor (int64, CUDA)
        Group identifier for each row (values in [0, num_groups)).
    supp_ids : torch.Tensor (int64, CUDA)
        Supplier key for each row.
    num_groups : int
        Total number of groups (host scalar).

    Returns
    -------
    torch.Tensor
        Int64 tensor of shape (num_groups,) with the distinct supplier count per group.
    """
    # Stack to (N,2), unique removes duplicate (group, supplier) pairs
    pairs = torch.stack([group_ids, supp_ids], dim=1)
    uniq = torch.unique(pairs, dim=0)

    # Count how many distinct suppliers per group using efficient bincount
    counts = torch.bincount(uniq[:, 0], minlength=num_groups)

    return counts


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
        String predicates and the equi‑join are executed with cuDF, which runs
        entirely on the GPU.  After the join we keep only the integer columns
        required for aggregation: a group identifier (derived from brand, type,
        size) and the supplier key.  These two int64 columns are transferred to
        PyTorch tensors on the GPU and processed by `_query_core`, which
        performs a fused distinct‑count using a single `torch.unique` call
        followed by an efficient `torch.bincount`.  This eliminates the
        Python‑level scatter‑add of the reference implementation and reduces
        HBM traffic, yielding a measurable speed‑up on H100.
    Params:
        excluded_brand (str): brand to exclude.
        excluded_type_prefix (str): type prefix to exclude (LIKE 'prefix%').
        sizes (tuple[int, ...]): allowed p_size values.
        bad_supplier_comment_pattern (str): SQL LIKE pattern for supplier comments to exclude.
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
    # 2) Bad suppliers (sub‑query)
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
    # 4) Join part ⨝ partsupp
    # ------------------------------------------------------------------
    joined = part_filtered.merge(
        ps_filtered, left_on="p_partkey", right_on="ps_partkey"
    )

    if len(joined) == 0:
        return cudf.DataFrame({
            "p_brand": cudf.Series([], dtype="object"),
            "p_type":  cudf.Series([], dtype="object"),
            "p_size":  cudf.Series([], dtype="int32"),
            "supplier_cnt": cudf.Series([], dtype="int64"),
        })

    # ------------------------------------------------------------------
    # 5) Factorize (p_brand, p_type, p_size) into integer group ids
    # ------------------------------------------------------------------
    # Drop duplicates to get one row per group and assign a dense id
    group_df = joined[["p_brand", "p_type", "p_size"]].drop_duplicates().reset_index(drop=True)
    group_df["_gid"] = cudf.Series(range(len(group_df)), dtype="int64")

    # Attach group ids back to the joined rows
    joined = joined.merge(group_df, on=["p_brand", "p_type", "p_size"])

    num_groups = len(group_df)

    # ------------------------------------------------------------------
    # 6) Transfer integer columns to GPU tensors
    # ------------------------------------------------------------------
    group_ids_t = torch.as_tensor(joined["_gid"].to_cupy(),
                                  dtype=torch.int64, device="cuda")
    supp_ids_t = torch.as_tensor(joined["ps_suppkey"].to_cupy(),
                                 dtype=torch.int64, device="cuda")

    # ------------------------------------------------------------------
    # 7) Distinct‑count per group (GPU‑only core)
    # ------------------------------------------------------------------
    counts_t = _query_core(group_ids_t, supp_ids_t, num_groups)

    # ------------------------------------------------------------------
    # 8) Assemble final result and order as required
    # ------------------------------------------------------------------
    result = cudf.DataFrame({
        "p_brand": group_df["p_brand"],
        "p_type":  group_df["p_type"],
        "p_size":  group_df["p_size"],
        "supplier_cnt": cudf.Series(counts_t.cpu(), dtype="int64"),
    })

    result = result.sort_values(
        by=["supplier_cnt", "p_brand", "p_type", "p_size"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    return result
