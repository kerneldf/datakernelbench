import torch
import cudf
import cupy as cp
import pandas as pd


def _query_core(
    itemrevenue: torch.Tensor,
    class_total_per_group: torch.Tensor,
) -> torch.Tensor:
    """Compute revenueratio = itemrevenue * 100 / class_total (elementwise)."""
    return itemrevenue * 100.0000 / class_total_per_group


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1999-02-22",
    date_hi: str = "1999-03-24",
    cat1: str = "Sports",
    cat2: str = "Books",
    cat3: str = "Home",
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, i_item_desc, i_category, i_class, i_current_price,
                sum(ss_ext_sales_price) AS itemrevenue,
                sum(ss_ext_sales_price)*100.0000/sum(sum(ss_ext_sales_price)) OVER (PARTITION BY i_class) AS revenueratio
         FROM store_sales, item, date_dim
         WHERE ss_item_sk = i_item_sk AND i_category IN ('Sports','Books','Home')
           AND ss_sold_date_sk = d_date_sk
           AND d_date BETWEEN DATE '1999-02-22' AND DATE '1999-03-24'
         GROUP BY i_item_id, i_item_desc, i_category, i_class, i_current_price
         ORDER BY i_category, i_class, i_item_id, i_item_desc, revenueratio;
    Description: Item revenue and revenue ratio within class for selected categories/date range.
    Params:
      date_lo (str): inclusive lower bound for d_date.
      date_hi (str): inclusive upper bound for d_date.
      cat1, cat2, cat3 (str): allowed categories.
    """
    df_store_sales = tables["store_sales"]
    df_item = tables["item"]
    df_date_dim = tables["date_dim"]

    date_lo_ts = pd.to_datetime(date_lo)
    date_hi_ts = pd.to_datetime(date_hi)

    # Filter date_dim
    dd_filtered = df_date_dim[
        (df_date_dim["d_date"] >= date_lo_ts) & (df_date_dim["d_date"] <= date_hi_ts)
    ][["d_date_sk"]]

    # Filter item by category
    item_mask = df_item["i_category"].isin([cat1, cat2, cat3])
    item_cols = ["i_item_sk", "i_item_id", "i_item_desc", "i_category", "i_class", "i_current_price"]
    item_filtered = df_item[item_mask][item_cols].reset_index(drop=True)
    item_filtered["i_current_price"] = item_filtered["i_current_price"].astype("float64")

    # Project store_sales
    ss_proj = df_store_sales[["ss_item_sk", "ss_sold_date_sk", "ss_ext_sales_price"]]

    # Join: store_sales -> date_dim
    ss_dd = ss_proj.merge(dd_filtered, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss_dd = ss_dd[["ss_item_sk", "ss_ext_sales_price"]]
    ss_dd["ss_ext_sales_price"] = ss_dd["ss_ext_sales_price"].astype("float64")

    # Join: -> item
    joined = ss_dd.merge(item_filtered, left_on="ss_item_sk", right_on="i_item_sk")

    # Aggregate per group
    group_cols = ["i_item_id", "i_item_desc", "i_category", "i_class", "i_current_price"]
    grouped = (
        joined.groupby(group_cols, dropna=False, sort=False)
        .agg({"ss_ext_sales_price": "sum"})
        .reset_index()
        .rename(columns={"ss_ext_sales_price": "itemrevenue"})
    )
    grouped["itemrevenue"] = grouped["itemrevenue"].astype("float64")

    # Window sum per i_class
    class_totals = (
        grouped[["i_class", "itemrevenue"]]
        .groupby("i_class", dropna=False, sort=False)
        .agg({"itemrevenue": "sum"})
        .reset_index()
        .rename(columns={"itemrevenue": "class_total"})
    )
    class_totals["class_total"] = class_totals["class_total"].astype("float64")

    grouped = grouped.merge(class_totals, on="i_class", how="left").reset_index(drop=True)

    # Compute revenueratio in torch
    itemrevenue_t = torch.as_tensor(grouped["itemrevenue"].to_cupy(), dtype=torch.float64)
    class_total_t = torch.as_tensor(grouped["class_total"].to_cupy(), dtype=torch.float64)
    revenueratio_t = _query_core(itemrevenue_t, class_total_t)

    # Bring torch tensors back into cudf via cupy (avoids torch->cudf direct conversion hazards)
    itemrevenue_cp = cp.asarray(itemrevenue_t.detach())
    revenueratio_cp = cp.asarray(revenueratio_t.detach())

    result = cudf.DataFrame({
        "i_item_id": grouped["i_item_id"].reset_index(drop=True),
        "i_item_desc": grouped["i_item_desc"].reset_index(drop=True),
        "i_category": grouped["i_category"].reset_index(drop=True),
        "i_class": grouped["i_class"].reset_index(drop=True),
        "i_current_price": grouped["i_current_price"].reset_index(drop=True),
        "itemrevenue": cudf.Series(itemrevenue_cp),
        "revenueratio": cudf.Series(revenueratio_cp),
    })

    result = result.sort_values(
        by=["i_category", "i_class", "i_item_id", "i_item_desc", "revenueratio"],
        na_position="first",
    ).reset_index(drop=True)

    return result
