import torch
import cudf
import pandas as pd
import numpy as np
from typing import Tuple


def _query_core(
    part_ids: torch.Tensor,
    sum_sales: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute avg(sum_sales) per partition; filter rows where
    abs(sum_sales - avg)/avg > threshold (avg <> 0).
    """
    if sum_sales.numel() == 0:
        empty_i = torch.empty(0, dtype=torch.int64, device=sum_sales.device)
        empty_f = torch.empty(0, dtype=torch.float64, device=sum_sales.device)
        return empty_i, empty_f, empty_f

    n_parts = int(part_ids.max().item()) + 1
    pid64 = part_ids.to(torch.int64)
    part_sum = torch.zeros(n_parts, dtype=torch.float64, device=sum_sales.device)
    part_cnt = torch.zeros(n_parts, dtype=torch.float64, device=sum_sales.device)
    part_sum.scatter_add_(0, pid64, sum_sales)
    part_cnt.scatter_add_(0, pid64, torch.ones_like(sum_sales))
    part_avg = part_sum / part_cnt

    avg_monthly_sales = part_avg[pid64]
    nonzero = avg_monthly_sales != 0.0
    safe_avg = torch.where(nonzero, avg_monthly_sales, torch.ones_like(avg_monthly_sales))
    ratio = torch.abs(sum_sales - avg_monthly_sales) / safe_avg
    mask = nonzero & (ratio > threshold)

    kept_idx = torch.nonzero(mask, as_tuple=False).flatten()
    return kept_idx, sum_sales[kept_idx], avg_monthly_sales[kept_idx]


def run_query(
    tables: dict[str, cudf.DataFrame],
    year_val: int = 1999,
    cat_set1: tuple = ("Books", "Electronics", "Sports"),
    class_set1: tuple = ("computers", "stereo", "football"),
    cat_set2: tuple = ("Men", "Jewelry", "Women"),
    class_set2: tuple = ("shirts", "birdal", "dresses"),
    threshold: float = 0.1,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_category, i_class, i_brand, s_store_name, s_company_name, d_moy,
         sum(ss_sales_price) AS sum_sales,
         avg(sum(ss_sales_price)) OVER (PARTITION BY i_category, i_brand, s_store_name, s_company_name) AS avg_monthly_sales
         FROM item, store_sales, date_dim, store
         WHERE ss_item_sk=i_item_sk AND ss_sold_date_sk=d_date_sk AND ss_store_sk=s_store_sk
           AND d_year=1999
           AND ((i_category IN ('Books','Electronics','Sports') AND i_class IN ('computers','stereo','football'))
             OR (i_category IN ('Men','Jewelry','Women') AND i_class IN ('shirts','birdal','dresses')))
         GROUP BY i_category, i_class, i_brand, s_store_name, s_company_name, d_moy
         HAVING CASE WHEN avg_monthly_sales <> 0 THEN abs(sum_sales-avg_monthly_sales)/avg_monthly_sales ELSE NULL END > 0.1
         ORDER BY sum_sales-avg_monthly_sales, s_store_name, ... LIMIT 100;
    Description: TPC-DS-style anomaly detection on monthly sales vs partition average.
    Params:
      year_val: filter year
      cat_set1, class_set1, cat_set2, class_set2: category/class filter sets
      threshold: anomaly ratio threshold
      top_n: row limit
    """
    df_item = tables["item"]
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]

    # Filter date_dim
    dd = df_date_dim[df_date_dim["d_year"] == year_val][["d_date_sk", "d_moy"]]

    # Filter item
    it = df_item
    cond1 = it["i_category"].isin(list(cat_set1)) & it["i_class"].isin(list(class_set1))
    cond2 = it["i_category"].isin(list(cat_set2)) & it["i_class"].isin(list(class_set2))
    it = it[cond1 | cond2][["i_item_sk", "i_category", "i_class", "i_brand"]]

    st = df_store[["s_store_sk", "s_store_name", "s_company_name"]]

    ss = df_store_sales[["ss_item_sk", "ss_sold_date_sk", "ss_store_sk", "ss_sales_price"]]
    ss = ss.dropna(subset=["ss_item_sk", "ss_sold_date_sk", "ss_store_sk", "ss_sales_price"])

    # GPU joins
    j1 = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j2 = j1.merge(it, left_on="ss_item_sk", right_on="i_item_sk")
    j3 = j2.merge(st, left_on="ss_store_sk", right_on="s_store_sk")

    group_cols = ["i_category", "i_class", "i_brand", "s_store_name", "s_company_name", "d_moy"]

    if len(j3) == 0:
        return cudf.DataFrame({
            "i_category": cudf.Series([], dtype="object"),
            "i_class": cudf.Series([], dtype="object"),
            "i_brand": cudf.Series([], dtype="object"),
            "s_store_name": cudf.Series([], dtype="object"),
            "s_company_name": cudf.Series([], dtype="object"),
            "d_moy": cudf.Series([], dtype="int32"),
            "sum_sales": cudf.Series([], dtype="float64"),
            "avg_monthly_sales": cudf.Series([], dtype="float64"),
        })

    grouped = (
        j3.groupby(group_cols, as_index=False, sort=False)["ss_sales_price"]
        .sum()
        .rename(columns={"ss_sales_price": "sum_sales"})
    )

    # Move grouped result to host for further (string) processing
    gp = grouped.to_pandas()

    part_tuples = list(zip(
        gp["i_category"].astype(str).tolist(),
        gp["i_brand"].astype(str).tolist(),
        gp["s_store_name"].astype(str).tolist(),
        gp["s_company_name"].astype(str).tolist(),
    ))
    part_map: dict = {}
    part_codes = np.empty(len(part_tuples), dtype=np.int64)
    for i, t in enumerate(part_tuples):
        c = part_map.get(t)
        if c is None:
            c = len(part_map)
            part_map[t] = c
        part_codes[i] = c

    sum_sales_np = gp["sum_sales"].astype("float64").to_numpy()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    part_ids_t = torch.as_tensor(part_codes, dtype=torch.int64, device=device)
    sum_sales_t = torch.as_tensor(sum_sales_np, dtype=torch.float64, device=device)

    kept_idx, kept_sum, kept_avg = _query_core(part_ids_t, sum_sales_t, threshold)

    kept_idx_np = kept_idx.detach().cpu().numpy()
    kept_sum_np = kept_sum.detach().cpu().numpy()
    kept_avg_np = kept_avg.detach().cpu().numpy()

    result = gp.iloc[kept_idx_np][group_cols].copy().reset_index(drop=True)
    result["sum_sales"] = kept_sum_np
    result["avg_monthly_sales"] = kept_avg_np
    result["__diff"] = result["sum_sales"] - result["avg_monthly_sales"]

    result = result.sort_values(
        by=[
            "__diff",
            "s_store_name",
            "i_category",
            "i_class",
            "i_brand",
            "s_company_name",
            "d_moy",
            "sum_sales",
            "avg_monthly_sales",
        ],
        ascending=True,
        kind="mergesort",
    ).head(top_n).drop(columns=["__diff"]).reset_index(drop=True)

    return cudf.DataFrame.from_pandas(result)
