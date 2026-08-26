import torch
import cudf
import numpy as np
import pandas as pd


def _query_core(
    i_class_idx: torch.Tensor,        # class index per group (size = num_groups)
    ws_ext_sales_price: torch.Tensor, # row-level
    row_group_id: torch.Tensor,       # row -> group id
    num_groups: int,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    itemrevenue = torch.zeros(num_groups, dtype=torch.float64, device=ws_ext_sales_price.device)
    itemrevenue.scatter_add_(0, row_group_id, ws_ext_sales_price)

    class_sum = torch.zeros(num_classes, dtype=torch.float64, device=ws_ext_sales_price.device)
    class_sum.scatter_add_(0, i_class_idx, itemrevenue)

    revenueratio = itemrevenue * 100.0 / class_sum[i_class_idx]
    return itemrevenue, revenueratio


def run_query(
    tables: dict[str, cudf.DataFrame],
    categories: tuple[str, ...] = ("Sports", "Books", "Home"),
    date_lo: str = "1999-02-22",
    date_hi: str = "1999-03-24",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, i_item_desc, i_category, i_class, i_current_price,
                sum(ws_ext_sales_price) AS itemrevenue,
                sum(ws_ext_sales_price)*100.0000/sum(sum(ws_ext_sales_price)) OVER (PARTITION BY i_class) AS revenueratio
         FROM web_sales, item, date_dim
         WHERE ws_item_sk = i_item_sk
           AND i_category IN ('Sports','Books','Home')
           AND ws_sold_date_sk = d_date_sk
           AND d_date BETWEEN DATE '1999-02-22' AND DATE '1999-03-24'
         GROUP BY i_item_id, i_item_desc, i_category, i_class, i_current_price
         ORDER BY i_category, i_class, i_item_id, i_item_desc, revenueratio
         LIMIT 100;
    Description: Web sales revenue per item with revenue-share ratio within class for given date window/categories.
    Params:
      categories (tuple): allowed i_category values.
      date_lo (str): lower bound on d_date inclusive.
      date_hi (str): upper bound on d_date inclusive.
      limit (int): TOP-N row count.
    """
    df_web_sales = tables["web_sales"]
    df_item = tables["item"]
    df_date_dim = tables["date_dim"]

    # Date filter using numpy datetime64[s] scalars
    date_lo_ts = np.datetime64(pd.to_datetime(date_lo).to_datetime64(), "s")
    date_hi_ts = np.datetime64(pd.to_datetime(date_hi).to_datetime64(), "s")
    d_date = df_date_dim["d_date"].astype("datetime64[s]")
    dd_mask = (d_date >= date_lo_ts) & (d_date <= date_hi_ts)
    dd = df_date_dim[dd_mask][["d_date_sk"]]

    # Category filter on item
    it = df_item[df_item["i_category"].isin(list(categories))][
        ["i_item_sk", "i_item_id", "i_item_desc", "i_category", "i_class", "i_current_price"]
    ]

    ws = df_web_sales[["ws_item_sk", "ws_sold_date_sk", "ws_ext_sales_price"]]

    # Joins
    j1 = ws.merge(dd, left_on="ws_sold_date_sk", right_on="d_date_sk")
    joined = j1.merge(it, left_on="ws_item_sk", right_on="i_item_sk")

    group_cols = ["i_item_id", "i_item_desc", "i_category", "i_class", "i_current_price"]

    unique_groups = joined[group_cols].drop_duplicates().reset_index(drop=True)
    unique_groups["__gid"] = cudf.Series(np.arange(len(unique_groups), dtype=np.int64))

    joined_with_gid = joined.merge(unique_groups, on=group_cols, how="left")

    unique_classes = unique_groups[["i_class"]].drop_duplicates().reset_index(drop=True)
    unique_classes["__cid"] = cudf.Series(np.arange(len(unique_classes), dtype=np.int64))
    unique_groups_with_cid = (
        unique_groups.merge(unique_classes, on="i_class", how="left")
        .sort_values("__gid")
        .reset_index(drop=True)
    )

    num_groups = len(unique_groups)
    num_classes = len(unique_classes)

    row_group_id_t = torch.as_tensor(joined_with_gid["__gid"].to_cupy(), dtype=torch.int64)
    ws_price_t = torch.as_tensor(joined_with_gid["ws_ext_sales_price"].to_cupy(), dtype=torch.float64)
    i_class_idx_t = torch.as_tensor(unique_groups_with_cid["__cid"].to_cupy(), dtype=torch.int64)

    itemrevenue_t, revenueratio_t = _query_core(
        i_class_idx_t,
        ws_price_t,
        row_group_id_t,
        num_groups,
        num_classes,
    )

    result = cudf.DataFrame({
        "i_item_id": unique_groups_with_cid["i_item_id"].reset_index(drop=True),
        "i_item_desc": unique_groups_with_cid["i_item_desc"].reset_index(drop=True),
        "i_category": unique_groups_with_cid["i_category"].reset_index(drop=True),
        "i_class": unique_groups_with_cid["i_class"].reset_index(drop=True),
        "i_current_price": unique_groups_with_cid["i_current_price"].reset_index(drop=True),
        "itemrevenue": cudf.Series(itemrevenue_t),
        "revenueratio": cudf.Series(revenueratio_t),
    })

    result = (
        result.sort_values(
            by=["i_category", "i_class", "i_item_id", "i_item_desc", "revenueratio"],
            ascending=[True, True, True, True, True],
        )
        .head(limit)
        .reset_index(drop=True)
    )

    return result
