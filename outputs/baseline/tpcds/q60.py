import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    item_ids_ss: torch.Tensor,
    sales_ss: torch.Tensor,
    item_ids_cs: torch.Tensor,
    sales_cs: torch.Tensor,
    item_ids_ws: torch.Tensor,
    sales_ws: torch.Tensor,
    top_n: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    all_ids = torch.cat([item_ids_ss, item_ids_cs, item_ids_ws])
    all_sales = torch.cat([sales_ss, sales_cs, sales_ws])

    # Treat NaN as 0 (SQL SUM ignores NULLs)
    all_sales = torch.nan_to_num(all_sales, nan=0.0)

    unique_ids, inverse = torch.unique(all_ids, return_inverse=True)
    totals = torch.zeros(unique_ids.shape[0], dtype=all_sales.dtype, device=all_sales.device)
    totals.scatter_add_(0, inverse, all_sales)

    n = min(top_n, unique_ids.shape[0])
    return unique_ids[:n], totals[:n]


def run_query(
    tables: dict[str, cudf.DataFrame],
    category_val: str = "Music",
    year_val: int = 1998,
    moy_val: int = 9,
    gmt_offset_val: float = -5.0,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q60 - Union of store_sales, catalog_sales, web_sales aggregated by i_item_id
         filtered to category 'Music', year 1998, month 9, gmt_offset = -5.
    Description: Computes total sales per item across three channels and returns top 100
                 ordered by i_item_id ASC, total_sales ASC.
    Params:
        category_val (str): item category filter.
        year_val (int): d_year filter.
        moy_val (int): d_moy filter.
        gmt_offset_val (float): ca_gmt_offset filter.
        top_n (int): LIMIT.
    """
    df_store_sales = tables["store_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]
    df_customer_address = tables["customer_address"]
    df_item = tables["item"]

    dd = df_date_dim[
        (df_date_dim["d_year"] == year_val) & (df_date_dim["d_moy"] == moy_val)
    ][["d_date_sk"]]

    ca = df_customer_address[
        df_customer_address["ca_gmt_offset"] == gmt_offset_val
    ][["ca_address_sk"]]

    music_item_ids = df_item[df_item["i_category"] == category_val][["i_item_id"]].drop_duplicates()

    item_full = df_item[["i_item_sk", "i_item_id"]].merge(
        music_item_ids, on="i_item_id", how="inner"
    )

    def aggregate_channel(
        df_sales: cudf.DataFrame,
        item_sk_col: str,
        date_sk_col: str,
        addr_sk_col: str,
        price_col: str,
    ) -> cudf.DataFrame:
        s = df_sales[[item_sk_col, date_sk_col, addr_sk_col, price_col]]
        s = s.merge(dd, left_on=date_sk_col, right_on="d_date_sk", how="inner")
        s = s.merge(ca, left_on=addr_sk_col, right_on="ca_address_sk", how="inner")
        s = s.merge(item_full, left_on=item_sk_col, right_on="i_item_sk", how="inner")
        out = s[["i_item_id", price_col]]
        # Drop rows with null i_item_id (cannot group on null in SQL)
        out = out.dropna(subset=["i_item_id"])
        return out

    ss_part = aggregate_channel(
        df_store_sales, "ss_item_sk", "ss_sold_date_sk", "ss_addr_sk", "ss_ext_sales_price"
    )
    cs_part = aggregate_channel(
        df_catalog_sales, "cs_item_sk", "cs_sold_date_sk", "cs_bill_addr_sk", "cs_ext_sales_price"
    )
    ws_part = aggregate_channel(
        df_web_sales, "ws_item_sk", "ws_sold_date_sk", "ws_bill_addr_sk", "ws_ext_sales_price"
    )

    # Fill null sales with 0
    ss_sales_filled = ss_part["ss_ext_sales_price"].fillna(0.0)
    cs_sales_filled = cs_part["cs_ext_sales_price"].fillna(0.0)
    ws_sales_filled = ws_part["ws_ext_sales_price"].fillna(0.0)

    # Build a unified categorical encoding for i_item_id
    all_ids_series = cudf.concat(
        [ss_part["i_item_id"], cs_part["i_item_id"], ws_part["i_item_id"]],
        ignore_index=True,
    )
    unique_categories = all_ids_series.unique().sort_values().reset_index(drop=True)
    cat_dtype = cudf.CategoricalDtype(categories=unique_categories, ordered=True)

    ss_codes = ss_part["i_item_id"].astype(cat_dtype).cat.codes.astype("int32")
    cs_codes = cs_part["i_item_id"].astype(cat_dtype).cat.codes.astype("int32")
    ws_codes = ws_part["i_item_id"].astype(cat_dtype).cat.codes.astype("int32")

    ss_ids_t = torch.as_tensor(ss_codes.to_cupy(), dtype=torch.int64)
    ss_sales_t = torch.as_tensor(ss_sales_filled.to_cupy(), dtype=torch.float64)
    cs_ids_t = torch.as_tensor(cs_codes.to_cupy(), dtype=torch.int64)
    cs_sales_t = torch.as_tensor(cs_sales_filled.to_cupy(), dtype=torch.float64)
    ws_ids_t = torch.as_tensor(ws_codes.to_cupy(), dtype=torch.int64)
    ws_sales_t = torch.as_tensor(ws_sales_filled.to_cupy(), dtype=torch.float64)

    code_t, total_t = _query_core(
        ss_ids_t, ss_sales_t,
        cs_ids_t, cs_sales_t,
        ws_ids_t, ws_sales_t,
        top_n,
    )

    codes_cudf = cudf.Series(code_t.cpu().numpy()).astype("int32")
    item_id_series = unique_categories.iloc[codes_cudf.to_pandas().values].reset_index(drop=True)
    item_id_series = cudf.Series(item_id_series)

    result = cudf.DataFrame({
        "i_item_id": item_id_series,
        "total_sales": cudf.Series(total_t),
    })

    result = result.sort_values(by=["i_item_id", "total_sales"]).reset_index(drop=True)
    return result.head(top_n)
