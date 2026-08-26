import torch
import cudf


def _query_core(
    manufact_ids: torch.Tensor,
    sales_prices: torch.Tensor,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    unique_ids, inverse = torch.unique(manufact_ids, return_inverse=True)
    totals = torch.zeros(unique_ids.numel(), dtype=sales_prices.dtype, device=sales_prices.device)
    totals.scatter_add_(0, inverse, sales_prices)

    k = min(top_n, totals.numel())
    order = torch.argsort(totals, stable=True)
    order = order[:k]
    return unique_ids[order], totals[order]


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_val: int = 1998,
    d_moy_val: int = 5,
    ca_gmt_offset_val: float = -5.0,
    i_category_val: str = "Electronics",
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: WITH ss AS (SELECT i_manufact_id, sum(ss_ext_sales_price) total_sales FROM store_sales, date_dim, customer_address, item WHERE i_manufact_id IN (SELECT i_manufact_id FROM item WHERE i_category IN ('Electronics')) AND ss_item_sk=i_item_sk AND ss_sold_date_sk=d_date_sk AND d_year=1998 AND d_moy=5 AND ss_addr_sk=ca_address_sk AND ca_gmt_offset=-5 GROUP BY i_manufact_id), cs AS (... catalog_sales ...), ws AS (... web_sales ...) SELECT i_manufact_id, sum(total_sales) total_sales FROM (SELECT * FROM ss UNION ALL SELECT * FROM cs UNION ALL SELECT * FROM ws) tmp1 GROUP BY i_manufact_id ORDER BY total_sales LIMIT 100;
    Description: Aggregates extended sales price per manufacturer across store/catalog/web sales for the given month/year and GMT offset, restricted to manufacturers that have at least one Electronics item.
    Params:
      d_year_val (int): year filter for date_dim.
      d_moy_val (int): month-of-year filter for date_dim.
      ca_gmt_offset_val (float): GMT offset filter for customer_address.
      i_category_val (str): item category filter.
      top_n (int): row limit after ordering.
    """
    df_store_sales = tables["store_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]
    df_customer_address = tables["customer_address"]
    df_item = tables["item"]

    # Filter date_dim
    dd = df_date_dim[(df_date_dim["d_year"] == d_year_val) & (df_date_dim["d_moy"] == d_moy_val)][["d_date_sk"]]

    # Filter customer_address
    ca = df_customer_address[df_customer_address["ca_gmt_offset"] == ca_gmt_offset_val][["ca_address_sk"]]

    # Electronics manufact ids - set of manufact_ids that have at least one Electronics item
    electronics_manufact_ids = (
        df_item[df_item["i_category"] == i_category_val]["i_manufact_id"]
        .dropna()
        .unique()
    )

    # Item lookup table: filter items whose manufact_id is in Electronics manufact set
    item_full = df_item[["i_item_sk", "i_manufact_id"]]
    item_filtered = item_full[item_full["i_manufact_id"].isin(electronics_manufact_ids)]

    def aggregate_channel(
        df_sales: cudf.DataFrame, item_col: str, date_col: str, addr_col: str, price_col: str
    ) -> tuple[cudf.Series, cudf.Series]:
        s = df_sales[[item_col, date_col, addr_col, price_col]]
        s = s.merge(dd, left_on=date_col, right_on="d_date_sk")
        s = s.merge(ca, left_on=addr_col, right_on="ca_address_sk")
        s = s.merge(item_filtered, left_on=item_col, right_on="i_item_sk")
        return s["i_manufact_id"], s[price_col]

    ss_mid, ss_p = aggregate_channel(
        df_store_sales, "ss_item_sk", "ss_sold_date_sk", "ss_addr_sk", "ss_ext_sales_price"
    )
    cs_mid, cs_p = aggregate_channel(
        df_catalog_sales, "cs_item_sk", "cs_sold_date_sk", "cs_bill_addr_sk", "cs_ext_sales_price"
    )
    ws_mid, ws_p = aggregate_channel(
        df_web_sales, "ws_item_sk", "ws_sold_date_sk", "ws_bill_addr_sk", "ws_ext_sales_price"
    )

    all_mid = cudf.concat([ss_mid, cs_mid, ws_mid], ignore_index=True)
    all_price = cudf.concat([ss_p, cs_p, ws_p], ignore_index=True)

    # Drop any rows with null price (defensive)
    notna_mask = all_price.notna() & all_mid.notna()
    all_mid = all_mid[notna_mask]
    all_price = all_price[notna_mask]

    manufact_ids_t = torch.as_tensor(all_mid.astype("int64").to_cupy(), dtype=torch.int64)
    sales_prices_t = torch.as_tensor(all_price.astype("float64").to_cupy(), dtype=torch.float64)

    ids_out, totals_out = _query_core(manufact_ids_t, sales_prices_t, top_n)

    return cudf.DataFrame({
        "i_manufact_id": ids_out,
        "total_sales": totals_out,
    })
