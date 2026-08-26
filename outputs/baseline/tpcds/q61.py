import torch
import cudf


def _query_core(
    ss_ext_sales_price_promo: torch.Tensor,
    ss_ext_sales_price_total: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    promotions = torch.sum(ss_ext_sales_price_promo)
    total = torch.sum(ss_ext_sales_price_total)
    ratio = (promotions / total) * 100.0
    return promotions, total, ratio


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_val: int = 1998,
    d_moy_val: int = 11,
    i_category_val: str = "Jewelry",
    ca_gmt_offset_val: float = -5.0,
    s_gmt_offset_val: float = -5.0,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q61 - ratio of promotional sales vs total sales for Jewelry.
    Description: Computes ratio of promotional sales to total sales for Jewelry items
                 in stores with gmt_offset=-5 during November 1998 for customers in -5 timezone.
    Params:
      d_year_val (int): year filter for date_dim.
      d_moy_val (int): month filter for date_dim.
      i_category_val (str): item category filter.
      ca_gmt_offset_val (float): customer address gmt offset filter.
      s_gmt_offset_val (float): store gmt offset filter.
    """
    df_store_sales = tables["store_sales"]
    df_store = tables["store"]
    df_promotion = tables["promotion"]
    df_date_dim = tables["date_dim"]
    df_customer = tables["customer"]
    df_customer_address = tables["customer_address"]
    df_item = tables["item"]

    dd = df_date_dim[
        (df_date_dim["d_year"] == d_year_val) & (df_date_dim["d_moy"] == d_moy_val)
    ][["d_date_sk"]]

    item_f = df_item[df_item["i_category"] == i_category_val][["i_item_sk"]]

    store_tmp = df_store[["s_store_sk", "s_gmt_offset"]]
    store_tmp = store_tmp.assign(s_gmt_offset=store_tmp["s_gmt_offset"].astype("float64"))
    store_f = store_tmp[store_tmp["s_gmt_offset"] == float(s_gmt_offset_val)][["s_store_sk"]]

    ca_tmp = df_customer_address[["ca_address_sk", "ca_gmt_offset"]]
    ca_tmp = ca_tmp.assign(ca_gmt_offset=ca_tmp["ca_gmt_offset"].astype("float64"))
    ca_f = ca_tmp[ca_tmp["ca_gmt_offset"] == float(ca_gmt_offset_val)][["ca_address_sk"]]

    # Handle nulls in promotion channel columns - fillna('N') so OR comparisons are safe
    promo_tmp = df_promotion[["p_promo_sk", "p_channel_dmail", "p_channel_email", "p_channel_tv"]]
    promo_tmp = promo_tmp.assign(
        p_channel_dmail=promo_tmp["p_channel_dmail"].fillna("N"),
        p_channel_email=promo_tmp["p_channel_email"].fillna("N"),
        p_channel_tv=promo_tmp["p_channel_tv"].fillna("N"),
    )
    promo_mask = (
        (promo_tmp["p_channel_dmail"] == "Y")
        | (promo_tmp["p_channel_email"] == "Y")
        | (promo_tmp["p_channel_tv"] == "Y")
    )
    promo_f = promo_tmp[promo_mask][["p_promo_sk"]]

    cust = df_customer[["c_customer_sk", "c_current_addr_sk"]]

    ss = df_store_sales[
        [
            "ss_sold_date_sk",
            "ss_store_sk",
            "ss_promo_sk",
            "ss_customer_sk",
            "ss_item_sk",
            "ss_ext_sales_price",
        ]
    ]

    base = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    base = base.merge(item_f, left_on="ss_item_sk", right_on="i_item_sk")
    base = base.merge(store_f, left_on="ss_store_sk", right_on="s_store_sk")
    base = base.merge(cust, left_on="ss_customer_sk", right_on="c_customer_sk")
    base = base.merge(ca_f, left_on="c_current_addr_sk", right_on="ca_address_sk")

    promo_branch = base.merge(promo_f, left_on="ss_promo_sk", right_on="p_promo_sk")

    promo_price_t = torch.as_tensor(
        promo_branch["ss_ext_sales_price"].astype("float64").fillna(0.0).to_cupy(),
        dtype=torch.float64,
    )
    total_price_t = torch.as_tensor(
        base["ss_ext_sales_price"].astype("float64").fillna(0.0).to_cupy(),
        dtype=torch.float64,
    )

    promotions_t, total_t, ratio_t = _query_core(promo_price_t, total_price_t)

    ratio_col = "((CAST(promotions AS DECIMAL(15, 4)) / CAST(total AS DECIMAL(15, 4))) * 100)"
    return cudf.DataFrame(
        {
            "promotions": [float(promotions_t.item())],
            "total": [float(total_t.item())],
            ratio_col: [float(ratio_t.item())],
        }
    )
