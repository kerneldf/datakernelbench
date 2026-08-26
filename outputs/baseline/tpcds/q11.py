import torch
import cudf
from typing import Tuple


def _query_core(
    s_first_yt: torch.Tensor,
    s_sec_yt: torch.Tensor,
    w_first_yt: torch.Tensor,
    w_sec_yt: torch.Tensor,
) -> torch.Tensor:
    # s_first_yt and w_first_yt are guaranteed > 0 by upstream filter,
    # so the CASE WHEN reduces to a plain ratio comparison.
    ratio_w = w_sec_yt / w_first_yt
    ratio_s = s_sec_yt / s_first_yt
    return ratio_w > ratio_s


def run_query(tables: dict[str, cudf.DataFrame], year: int = 2001) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q4-style. WITH year_total compares store-sales vs web-sales growth
         ratios (year+1 / year) per customer, returning the top 100 customers
         (ordered by t_s_secyear identity columns) where the web growth ratio
         exceeds the store growth ratio (with first-year > 0 filters).
    Description: Builds per-customer per-year totals for store_sales and web_sales,
                 self-joins year and year+1 across both channels, then keeps rows
                 where web_ratio > store_ratio. Returns top 100 ordered by
                 t_s_secyear identity columns.
    Params: year (int): the base year (firstyear). Second year is year+1.
    """
    df_customer = tables["customer"]
    df_store_sales = tables["store_sales"]
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]

    # Restrict date_dim to the two relevant years
    dd = df_date_dim[df_date_dim["d_year"].isin([year, year + 1])][["d_date_sk", "d_year"]]

    group_cols = [
        "c_customer_id",
        "c_first_name",
        "c_last_name",
        "c_preferred_cust_flag",
        "c_birth_country",
        "c_login",
        "c_email_address",
        "d_year",
    ]

    # Store sales aggregation
    ss = df_store_sales[
        ["ss_customer_sk", "ss_sold_date_sk", "ss_ext_list_price", "ss_ext_discount_amt"]
    ]
    ss = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss = ss.merge(df_customer, left_on="ss_customer_sk", right_on="c_customer_sk")
    ss["yt"] = ss["ss_ext_list_price"] - ss["ss_ext_discount_amt"]
    s_yt = (
        ss.groupby(group_cols, dropna=False)
        .agg({"yt": "sum"})
        .reset_index()
        .rename(columns={"yt": "year_total"})
    )

    # Web sales aggregation
    ws = df_web_sales[
        ["ws_bill_customer_sk", "ws_sold_date_sk", "ws_ext_list_price", "ws_ext_discount_amt"]
    ]
    ws = ws.merge(dd, left_on="ws_sold_date_sk", right_on="d_date_sk")
    ws = ws.merge(df_customer, left_on="ws_bill_customer_sk", right_on="c_customer_sk")
    ws["yt"] = ws["ws_ext_list_price"] - ws["ws_ext_discount_amt"]
    w_yt = (
        ws.groupby(group_cols, dropna=False)
        .agg({"yt": "sum"})
        .reset_index()
        .rename(columns={"yt": "year_total"})
    )

    # Build the four virtual aliases (CTE filters)
    s_first = (
        s_yt[(s_yt["d_year"] == year) & (s_yt["year_total"] > 0)][
            ["c_customer_id", "year_total"]
        ]
        .rename(columns={"year_total": "s_first_yt"})
    )
    s_sec = (
        s_yt[s_yt["d_year"] == (year + 1)][
            [
                "c_customer_id",
                "c_first_name",
                "c_last_name",
                "c_preferred_cust_flag",
                "year_total",
            ]
        ]
        .rename(columns={"year_total": "s_sec_yt"})
    )
    w_first = (
        w_yt[(w_yt["d_year"] == year) & (w_yt["year_total"] > 0)][
            ["c_customer_id", "year_total"]
        ]
        .rename(columns={"year_total": "w_first_yt"})
    )
    w_sec = (
        w_yt[w_yt["d_year"] == (year + 1)][["c_customer_id", "year_total"]]
        .rename(columns={"year_total": "w_sec_yt"})
    )

    # Join all four on customer_id
    joined = s_sec.merge(s_first, on="c_customer_id", how="inner")
    joined = joined.merge(w_first, on="c_customer_id", how="inner")
    joined = joined.merge(w_sec, on="c_customer_id", how="inner")

    if len(joined) == 0:
        return cudf.DataFrame(
            {
                "customer_id": cudf.Series([], dtype="object"),
                "customer_first_name": cudf.Series([], dtype="object"),
                "customer_last_name": cudf.Series([], dtype="object"),
                "customer_preferred_cust_flag": cudf.Series([], dtype="object"),
            }
        )

    # Apply ratio comparison via the torch core
    s_first_t = torch.as_tensor(joined["s_first_yt"].to_cupy(), dtype=torch.float64)
    s_sec_t = torch.as_tensor(joined["s_sec_yt"].to_cupy(), dtype=torch.float64)
    w_first_t = torch.as_tensor(joined["w_first_yt"].to_cupy(), dtype=torch.float64)
    w_sec_t = torch.as_tensor(joined["w_sec_yt"].to_cupy(), dtype=torch.float64)

    mask_t = _query_core(s_first_t, s_sec_t, w_first_t, w_sec_t)
    mask_series = cudf.Series(mask_t)

    filtered = joined[mask_series].reset_index(drop=True)

    out = cudf.DataFrame(
        {
            "customer_id": filtered["c_customer_id"],
            "customer_first_name": filtered["c_first_name"],
            "customer_last_name": filtered["c_last_name"],
            "customer_preferred_cust_flag": filtered["c_preferred_cust_flag"],
        }
    )

    out = out.sort_values(
        by=[
            "customer_id",
            "customer_first_name",
            "customer_last_name",
            "customer_preferred_cust_flag",
        ],
        na_position="first",
    ).head(100).reset_index(drop=True)

    return out
