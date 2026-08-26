import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    cust_sk: torch.Tensor,
    ss_price: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    unique_cust, inv = torch.unique(cust_sk, return_inverse=True)
    revenue = torch.zeros(unique_cust.shape[0], dtype=torch.float64, device=ss_price.device)
    revenue.scatter_add_(0, inv, ss_price.to(torch.float64))

    segment = torch.round(revenue / 50.0).to(torch.int64)

    unique_seg, counts = torch.unique(segment, return_counts=True)

    order1 = torch.argsort(counts, stable=True)
    seg_s = unique_seg[order1]
    cnt_s = counts[order1]
    order2 = torch.argsort(seg_s, stable=True)
    seg_final = seg_s[order2]
    cnt_final = cnt_s[order2]

    seg_final = seg_final[:100]
    cnt_final = cnt_final[:100]
    return seg_final, cnt_final


def run_query(
    tables: dict[str, cudf.DataFrame],
    i_category_val: str = "Women",
    i_class_val: str = "maternity",
    d_year_val: int = 1998,
    d_moy_val: int = 12,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q54 — segment customers by revenue from store sales.
    Description: Computes revenue segments (revenue/50 rounded) and counts customers per segment.
    Params:
      i_category_val (str): item category filter.
      i_class_val (str): item class filter.
      d_year_val (int): year for date_dim filter.
      d_moy_val (int): month for date_dim filter.
    """
    df_catalog_sales = tables["catalog_sales"]
    df_web_sales = tables["web_sales"]
    df_item = tables["item"]
    df_date_dim = tables["date_dim"]
    df_customer = tables["customer"]
    df_store_sales = tables["store_sales"]
    df_customer_address = tables["customer_address"]
    df_store = tables["store"]

    dd_filt = df_date_dim[
        (df_date_dim["d_year"] == d_year_val) & (df_date_dim["d_moy"] == d_moy_val)
    ]

    month_seq_val = int(dd_filt["d_month_seq"].unique().to_pandas().iloc[0])
    lo_month_seq = month_seq_val + 1
    hi_month_seq = month_seq_val + 3

    dec1998_date_sks = dd_filt[["d_date_sk"]]

    cs = df_catalog_sales[["cs_sold_date_sk", "cs_bill_customer_sk", "cs_item_sk"]].rename(
        columns={
            "cs_sold_date_sk": "sold_date_sk",
            "cs_bill_customer_sk": "customer_sk",
            "cs_item_sk": "item_sk",
        }
    )
    ws = df_web_sales[["ws_sold_date_sk", "ws_bill_customer_sk", "ws_item_sk"]].rename(
        columns={
            "ws_sold_date_sk": "sold_date_sk",
            "ws_bill_customer_sk": "customer_sk",
            "ws_item_sk": "item_sk",
        }
    )
    cs_or_ws = cudf.concat([cs, ws], ignore_index=True)

    cs_or_ws = cs_or_ws.merge(
        dec1998_date_sks, left_on="sold_date_sk", right_on="d_date_sk"
    )

    item_filt = df_item[
        (df_item["i_category"] == i_category_val) & (df_item["i_class"] == i_class_val)
    ][["i_item_sk"]]
    cs_or_ws = cs_or_ws.merge(item_filt, left_on="item_sk", right_on="i_item_sk")

    cust_cols = df_customer[["c_customer_sk", "c_current_addr_sk"]]
    my_customers = cust_cols.merge(
        cs_or_ws[["customer_sk"]], left_on="c_customer_sk", right_on="customer_sk"
    )[["c_customer_sk", "c_current_addr_sk"]].drop_duplicates()

    dd_range = df_date_dim[
        (df_date_dim["d_month_seq"] >= lo_month_seq)
        & (df_date_dim["d_month_seq"] <= hi_month_seq)
    ][["d_date_sk"]]

    ss = df_store_sales[
        ["ss_sold_date_sk", "ss_customer_sk", "ss_ext_sales_price"]
    ].merge(dd_range, left_on="ss_sold_date_sk", right_on="d_date_sk")

    ss = ss.merge(my_customers, left_on="ss_customer_sk", right_on="c_customer_sk")

    ca = df_customer_address[["ca_address_sk", "ca_county", "ca_state"]]
    ss = ss.merge(ca, left_on="c_current_addr_sk", right_on="ca_address_sk")

    # Do NOT dedupe store: SQL semantics multiply by matching stores in (county,state)
    st = df_store[["s_county", "s_state"]]
    ss = ss.merge(
        st,
        left_on=["ca_county", "ca_state"],
        right_on=["s_county", "s_state"],
    )

    cust_t = torch.as_tensor(ss["c_customer_sk"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(ss["ss_ext_sales_price"].to_cupy(), dtype=torch.float64)

    seg_t, cnt_t = _query_core(cust_t, price_t)
    seg_base_t = seg_t * 50

    return cudf.DataFrame(
        {
            "SEGMENT": seg_t,
            "num_customers": cnt_t.to(torch.int64),
            "segment_base": seg_base_t,
        }
    )
