import torch
import cudf
import pandas as pd


def _query_core(
    has_store: torch.Tensor,
    has_web: torch.Tensor,
    has_catalog: torch.Tensor,
) -> torch.Tensor:
    return has_store & (~has_web) & (~has_catalog)


def run_query(
    tables: dict[str, cudf.DataFrame],
    states: tuple[str, ...] = ("KY", "GA", "NM"),
    d_year_val: int = 2001,
    d_moy_lo: int = 4,
    d_moy_hi: int = 6,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q10 - customer demographics counts by gender/marital/education/
         purchase_estimate/credit_rating filtered by state and existence in
         store_sales but not web_sales nor catalog_sales for given year/quarter.
    Description: Aggregates customer demographics with EXISTS/NOT EXISTS semantics.
    Params: states, d_year_val, d_moy_lo, d_moy_hi, top_n.
    """
    df_customer = tables["customer"]
    df_customer_address = tables["customer_address"]
    df_customer_demographics = tables["customer_demographics"]
    df_store_sales = tables["store_sales"]
    df_web_sales = tables["web_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_date_dim = tables["date_dim"]

    # 1) Filter date_dim
    dd = df_date_dim[
        (df_date_dim["d_year"] == d_year_val)
        & (df_date_dim["d_moy"] >= d_moy_lo)
        & (df_date_dim["d_moy"] <= d_moy_hi)
    ][["d_date_sk"]]

    # 2) Filter customer_address by state
    ca = df_customer_address[df_customer_address["ca_state"].isin(list(states))][
        ["ca_address_sk"]
    ]

    # 3) Join customer with filtered address
    cust = df_customer[
        ["c_customer_sk", "c_current_addr_sk", "c_current_cdemo_sk"]
    ].dropna().merge(
        ca, left_on="c_current_addr_sk", right_on="ca_address_sk", how="inner"
    )

    # 4) Join with customer_demographics
    cust = cust.merge(
        df_customer_demographics[
            [
                "cd_demo_sk",
                "cd_gender",
                "cd_marital_status",
                "cd_education_status",
                "cd_purchase_estimate",
                "cd_credit_rating",
            ]
        ],
        left_on="c_current_cdemo_sk",
        right_on="cd_demo_sk",
        how="inner",
    )

    # 5) Distinct customer_sk per channel that match the date filter
    ss_cust = (
        df_store_sales[["ss_customer_sk", "ss_sold_date_sk"]]
        .merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk", how="inner")
        ["ss_customer_sk"]
        .dropna()
        .unique()
    )
    ws_cust = (
        df_web_sales[["ws_bill_customer_sk", "ws_sold_date_sk"]]
        .merge(dd, left_on="ws_sold_date_sk", right_on="d_date_sk", how="inner")
        ["ws_bill_customer_sk"]
        .dropna()
        .unique()
    )
    cs_cust = (
        df_catalog_sales[["cs_ship_customer_sk", "cs_sold_date_sk"]]
        .merge(dd, left_on="cs_sold_date_sk", right_on="d_date_sk", how="inner")
        ["cs_ship_customer_sk"]
        .dropna()
        .unique()
    )

    # Compute existence membership flags via isin
    has_store_s = cust["c_customer_sk"].isin(ss_cust)
    has_web_s = cust["c_customer_sk"].isin(ws_cust)
    has_catalog_s = cust["c_customer_sk"].isin(cs_cust)

    has_store_t = torch.as_tensor(has_store_s.to_cupy(), dtype=torch.bool)
    has_web_t = torch.as_tensor(has_web_s.to_cupy(), dtype=torch.bool)
    has_catalog_t = torch.as_tensor(has_catalog_s.to_cupy(), dtype=torch.bool)

    mask_t = _query_core(has_store_t, has_web_t, has_catalog_t)

    # Apply mask
    mask_cudf = cudf.Series(mask_t)
    filtered = cust[mask_cudf]

    # 6) Group by and count
    grouped = (
        filtered.groupby(
            [
                "cd_gender",
                "cd_marital_status",
                "cd_education_status",
                "cd_purchase_estimate",
                "cd_credit_rating",
            ],
            dropna=False,
        )
        .size()
        .reset_index()
        .rename(columns={0: "cnt1"})
    )

    grouped["cnt2"] = grouped["cnt1"]
    grouped["cnt3"] = grouped["cnt1"]

    # 7) Order and limit
    grouped = grouped.sort_values(
        [
            "cd_gender",
            "cd_marital_status",
            "cd_education_status",
            "cd_purchase_estimate",
            "cd_credit_rating",
        ]
    ).head(top_n)

    return grouped[
        [
            "cd_gender",
            "cd_marital_status",
            "cd_education_status",
            "cnt1",
            "cd_purchase_estimate",
            "cnt2",
            "cd_credit_rating",
            "cnt3",
        ]
    ].reset_index(drop=True)
