import torch
import cudf
import cupy


def _query_core(
    s_first_yt: torch.Tensor,
    s_sec_yt: torch.Tensor,
    c_first_yt: torch.Tensor,
    c_sec_yt: torch.Tensor,
    w_first_yt: torch.Tensor,
    w_sec_yt: torch.Tensor,
) -> torch.Tensor:
    # All *_first_yt are guaranteed > 0 by upstream filters,
    # so the SQL CASE expressions evaluate directly to ratios.
    c_ratio = c_sec_yt / c_first_yt
    s_ratio = s_sec_yt / s_first_yt
    w_ratio = w_sec_yt / w_first_yt
    mask = (c_ratio > s_ratio) & (c_ratio > w_ratio)
    return mask


def _build_year_total(
    df_customer: cudf.DataFrame,
    df_sales: cudf.DataFrame,
    df_date_dim: cudf.DataFrame,
    cust_sk_col: str,
    date_sk_col: str,
    ext_list_price_col: str,
    ext_wholesale_cost_col: str,
    ext_discount_amt_col: str,
    ext_sales_price_col: str,
    year_lo: int,
    year_hi: int,
) -> cudf.DataFrame:
    dd = df_date_dim[(df_date_dim["d_year"] >= year_lo) & (df_date_dim["d_year"] <= year_hi)][
        ["d_date_sk", "d_year"]
    ]
    s = df_sales[
        [
            cust_sk_col,
            date_sk_col,
            ext_list_price_col,
            ext_wholesale_cost_col,
            ext_discount_amt_col,
            ext_sales_price_col,
        ]
    ]
    sd = s.merge(dd, left_on=date_sk_col, right_on="d_date_sk")
    joined = sd.merge(
        df_customer[
            [
                "c_customer_sk",
                "c_customer_id",
                "c_first_name",
                "c_last_name",
                "c_preferred_cust_flag",
                "c_birth_country",
                "c_login",
                "c_email_address",
            ]
        ],
        left_on=cust_sk_col,
        right_on="c_customer_sk",
    )

    val = (
        (
            joined[ext_list_price_col]
            - joined[ext_wholesale_cost_col]
            - joined[ext_discount_amt_col]
        )
        + joined[ext_sales_price_col]
    ) / 2.0
    joined = joined.assign(_yt_val=val.astype("float64"))

    grouped = (
        joined.groupby(
            [
                "c_customer_id",
                "c_first_name",
                "c_last_name",
                "c_preferred_cust_flag",
                "c_birth_country",
                "c_login",
                "c_email_address",
                "d_year",
            ],
            dropna=False,
        )["_yt_val"]
        .sum()
        .reset_index()
        .rename(
            columns={
                "c_customer_id": "customer_id",
                "c_first_name": "customer_first_name",
                "c_last_name": "customer_last_name",
                "c_preferred_cust_flag": "customer_preferred_cust_flag",
                "d_year": "dyear",
                "_yt_val": "year_total",
            }
        )
    )
    return grouped[
        [
            "customer_id",
            "customer_first_name",
            "customer_last_name",
            "customer_preferred_cust_flag",
            "dyear",
            "year_total",
        ]
    ]


def run_query(
    tables: dict[str, cudf.DataFrame],
    first_year: int = 2001,
    second_year: int = 2002,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q4 — customer year-over-year sales analysis comparing store, catalog,
         and web channel growth ratios between first_year and second_year.
    Description: Builds the year_total CTE for store/catalog/web sales, then
                 joins six instances (s_first, s_sec, c_first, c_sec, w_first, w_sec)
                 on customer_id and filters where catalog growth ratio exceeds both
                 store and web growth ratios. Returns top 100 customers ordered by id.
    Params:
        first_year (int): the base year (default 2001).
        second_year (int): the comparison year (default 2002).
        top_n (int): row limit (default 100).
    """
    df_customer = tables["customer"]
    df_store_sales = tables["store_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]

    yt_s = _build_year_total(
        df_customer,
        df_store_sales,
        df_date_dim,
        "ss_customer_sk",
        "ss_sold_date_sk",
        "ss_ext_list_price",
        "ss_ext_wholesale_cost",
        "ss_ext_discount_amt",
        "ss_ext_sales_price",
        first_year,
        second_year,
    )
    yt_c = _build_year_total(
        df_customer,
        df_catalog_sales,
        df_date_dim,
        "cs_bill_customer_sk",
        "cs_sold_date_sk",
        "cs_ext_list_price",
        "cs_ext_wholesale_cost",
        "cs_ext_discount_amt",
        "cs_ext_sales_price",
        first_year,
        second_year,
    )
    yt_w = _build_year_total(
        df_customer,
        df_web_sales,
        df_date_dim,
        "ws_bill_customer_sk",
        "ws_sold_date_sk",
        "ws_ext_list_price",
        "ws_ext_wholesale_cost",
        "ws_ext_discount_amt",
        "ws_ext_sales_price",
        first_year,
        second_year,
    )

    # First-year subsets (year_total > 0)
    s_first = yt_s[(yt_s["dyear"] == first_year) & (yt_s["year_total"] > 0.0)][
        ["customer_id", "year_total"]
    ].rename(columns={"year_total": "s_first_yt"})
    c_first = yt_c[(yt_c["dyear"] == first_year) & (yt_c["year_total"] > 0.0)][
        ["customer_id", "year_total"]
    ].rename(columns={"year_total": "c_first_yt"})
    w_first = yt_w[(yt_w["dyear"] == first_year) & (yt_w["year_total"] > 0.0)][
        ["customer_id", "year_total"]
    ].rename(columns={"year_total": "w_first_yt"})

    # Second-year subsets — keep customer attributes from t_s_secyear
    s_sec = yt_s[yt_s["dyear"] == second_year][
        [
            "customer_id",
            "customer_first_name",
            "customer_last_name",
            "customer_preferred_cust_flag",
            "year_total",
        ]
    ].rename(columns={"year_total": "s_sec_yt"})
    c_sec = yt_c[yt_c["dyear"] == second_year][["customer_id", "year_total"]].rename(
        columns={"year_total": "c_sec_yt"}
    )
    w_sec = yt_w[yt_w["dyear"] == second_year][["customer_id", "year_total"]].rename(
        columns={"year_total": "w_sec_yt"}
    )

    # Six-way join on customer_id
    j = s_sec.merge(s_first, on="customer_id")
    j = j.merge(c_first, on="customer_id")
    j = j.merge(c_sec, on="customer_id")
    j = j.merge(w_first, on="customer_id")
    j = j.merge(w_sec, on="customer_id")

    if len(j) == 0:
        return cudf.DataFrame(
            {
                "customer_id": cudf.Series([], dtype=j["customer_id"].dtype if "customer_id" in j.columns else "object"),
                "customer_first_name": cudf.Series([], dtype="object"),
                "customer_last_name": cudf.Series([], dtype="object"),
                "customer_preferred_cust_flag": cudf.Series([], dtype="object"),
            }
        )

    s_first_t = torch.as_tensor(j["s_first_yt"].to_cupy(), dtype=torch.float64)
    s_sec_t = torch.as_tensor(j["s_sec_yt"].to_cupy(), dtype=torch.float64)
    c_first_t = torch.as_tensor(j["c_first_yt"].to_cupy(), dtype=torch.float64)
    c_sec_t = torch.as_tensor(j["c_sec_yt"].to_cupy(), dtype=torch.float64)
    w_first_t = torch.as_tensor(j["w_first_yt"].to_cupy(), dtype=torch.float64)
    w_sec_t = torch.as_tensor(j["w_sec_yt"].to_cupy(), dtype=torch.float64)

    mask_t = _query_core(s_first_t, s_sec_t, c_first_t, c_sec_t, w_first_t, w_sec_t)
    mask_series = cudf.Series(cupy.asarray(mask_t))

    filtered = j[mask_series][
        [
            "customer_id",
            "customer_first_name",
            "customer_last_name",
            "customer_preferred_cust_flag",
        ]
    ]

    sorted_df = filtered.sort_values(
        by=[
            "customer_id",
            "customer_first_name",
            "customer_last_name",
            "customer_preferred_cust_flag",
        ],
        na_position="first",
    ).head(top_n)

    return sorted_df.reset_index(drop=True)
