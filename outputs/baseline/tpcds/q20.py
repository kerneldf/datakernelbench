import torch
import cudf
import cupy
import numpy as np
import pandas as pd


def _query_core(
    cs_ext_sales_price: torch.Tensor,
    group_ids: torch.Tensor,
    class_ids: torch.Tensor,
    num_groups: int,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Aggregate sum(cs_ext_sales_price) per group
    itemrevenue = torch.zeros(num_groups, dtype=torch.float64, device=cs_ext_sales_price.device)
    itemrevenue.scatter_add_(0, group_ids, cs_ext_sales_price)

    # Per group: which class does it belong to?
    group_class = torch.zeros(num_groups, dtype=torch.int64, device=cs_ext_sales_price.device)
    group_class.scatter_(0, group_ids, class_ids)

    # Sum revenue per class (window partition)
    class_revenue = torch.zeros(num_classes, dtype=torch.float64, device=cs_ext_sales_price.device)
    class_revenue.scatter_add_(0, group_class, itemrevenue)

    # revenueratio = itemrevenue * 100.0000 / class_revenue[group_class]
    revenueratio = itemrevenue * 100.0000 / class_revenue[group_class]

    group_idx = torch.arange(num_groups, dtype=torch.int64, device=cs_ext_sales_price.device)
    return group_idx, itemrevenue, revenueratio


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1999-02-22",
    date_hi: str = "1999-03-24",
    cat1: str = "Sports",
    cat2: str = "Books",
    cat3: str = "Home",
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, i_item_desc, i_category, i_class, i_current_price,
                sum(cs_ext_sales_price) AS itemrevenue,
                sum(cs_ext_sales_price)*100.0000/sum(sum(cs_ext_sales_price))
                  OVER (PARTITION BY i_class) AS revenueratio
         FROM catalog_sales, item, date_dim
         WHERE cs_item_sk = i_item_sk
           AND i_category IN ('Sports','Books','Home')
           AND cs_sold_date_sk = d_date_sk
           AND d_date BETWEEN '1999-02-22' AND '1999-03-24'
         GROUP BY i_item_id, i_item_desc, i_category, i_class, i_current_price
         ORDER BY i_category, i_class, i_item_id, i_item_desc, revenueratio
         LIMIT 100;
    Description: TPC-DS Q98-style category revenue ratio per class.
    Params:
        date_lo, date_hi (str): inclusive sale-date window.
        cat1, cat2, cat3 (str): item categories filter.
        top_n (int): row limit.
    """
    df_cs = tables["catalog_sales"]
    df_item = tables["item"]
    df_date = tables["date_dim"]

    # Filter date_dim by date range
    d_lo = np.datetime64(pd.to_datetime(date_lo), "s")
    d_hi = np.datetime64(pd.to_datetime(date_hi), "s")
    d_date_col = df_date["d_date"].astype("datetime64[s]")
    date_f = df_date[(d_date_col >= d_lo) & (d_date_col <= d_hi)][["d_date_sk"]]

    # Filter item by category
    item_f = df_item[df_item["i_category"].isin([cat1, cat2, cat3])][
        ["i_item_sk", "i_item_id", "i_item_desc", "i_category", "i_class", "i_current_price"]
    ]

    # Joins
    cs = df_cs[["cs_item_sk", "cs_sold_date_sk", "cs_ext_sales_price"]]
    j1 = cs.merge(date_f, left_on="cs_sold_date_sk", right_on="d_date_sk")
    j2 = j1.merge(item_f, left_on="cs_item_sk", right_on="i_item_sk")

    group_cols = ["i_item_id", "i_item_desc", "i_category", "i_class", "i_current_price"]

    # Distinct groups
    unique_groups = j2[group_cols].drop_duplicates().reset_index(drop=True)
    unique_groups["__gid"] = cudf.Series(cupy.arange(len(unique_groups), dtype="int64"))

    # Map class -> class id
    unique_classes = unique_groups[["i_class"]].drop_duplicates().reset_index(drop=True)
    unique_classes["__cid"] = cudf.Series(cupy.arange(len(unique_classes), dtype="int64"))
    unique_groups = unique_groups.merge(unique_classes, on="i_class")
    unique_groups = unique_groups.sort_values("__gid").reset_index(drop=True)

    # Attach gid and cid to rows
    j2 = j2.merge(unique_groups[group_cols + ["__gid", "__cid"]], on=group_cols)

    num_groups = len(unique_groups)
    num_classes = len(unique_classes)

    group_ids_t = torch.as_tensor(j2["__gid"].to_cupy(), dtype=torch.int64)
    class_ids_t = torch.as_tensor(j2["__cid"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(j2["cs_ext_sales_price"].to_cupy(), dtype=torch.float64)

    _, itemrev_t, ratio_t = _query_core(
        price_t, group_ids_t, class_ids_t, num_groups, num_classes
    )

    # Assemble result
    result = unique_groups[group_cols].copy()
    result["itemrevenue"] = cudf.Series(itemrev_t)
    result["revenueratio"] = cudf.Series(ratio_t)

    result = result.sort_values(
        by=["i_category", "i_class", "i_item_id", "i_item_desc", "revenueratio"],
        na_position="first",
    ).head(top_n).reset_index(drop=True)

    return result[
        [
            "i_item_id",
            "i_item_desc",
            "i_category",
            "i_class",
            "i_current_price",
            "itemrevenue",
            "revenueratio",
        ]
    ]
