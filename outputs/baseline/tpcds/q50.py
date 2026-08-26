import torch
import cudf
import typing


def _query_core(
    sr_returned_date_sk: torch.Tensor,
    ss_sold_date_sk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    diff = sr_returned_date_sk - ss_sold_date_sk
    b30 = (diff <= 30).to(torch.int64)
    b60 = ((diff > 30) & (diff <= 60)).to(torch.int64)
    b90 = ((diff > 60) & (diff <= 90)).to(torch.int64)
    b120 = ((diff > 90) & (diff <= 120)).to(torch.int64)
    bgt = (diff > 120).to(torch.int64)
    return b30, b60, b90, b120, bgt


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_val: int = 2001,
    d_moy_val: int = 8,
) -> cudf.DataFrame:
    """
    SQL: SELECT s_store_name, s_company_id, s_street_number, s_street_name, s_street_type,
         s_suite_number, s_city, s_county, s_state, s_zip,
         sum(CASE WHEN (sr_returned_date_sk - ss_sold_date_sk <= 30) THEN 1 ELSE 0 END) AS "30 days",
         ... FROM store_sales, store_returns, store, date_dim d1, date_dim d2
         WHERE d2.d_year = 2001 AND d2.d_moy = 8 AND ... GROUP BY ... ORDER BY ... LIMIT 100;
    Description: Aggregates store-return delay buckets per store, filtering returns to a target year/month.
    Params:
      d_year_val (int): year filter on d2.
      d_moy_val (int): month-of-year filter on d2.
    """
    df_store_sales = tables["store_sales"]
    df_store_returns = tables["store_returns"]
    df_store = tables["store"]
    df_date_dim = tables["date_dim"]

    # d2: filter date_dim by year & moy
    d2 = df_date_dim[
        (df_date_dim["d_year"] == d_year_val) & (df_date_dim["d_moy"] == d_moy_val)
    ][["d_date_sk"]].rename(columns={"d_date_sk": "d2_date_sk"})

    # d1: all date_dim d_date_sk
    d1 = df_date_dim[["d_date_sk"]].rename(columns={"d_date_sk": "d1_date_sk"})

    # store_returns: drop rows with NULL join keys
    sr = df_store_returns[
        ["sr_ticket_number", "sr_item_sk", "sr_returned_date_sk", "sr_customer_sk"]
    ].dropna()
    sr = sr.merge(d2, left_on="sr_returned_date_sk", right_on="d2_date_sk")

    # store_sales: drop rows with NULL join keys
    ss = df_store_sales[
        [
            "ss_ticket_number",
            "ss_item_sk",
            "ss_sold_date_sk",
            "ss_customer_sk",
            "ss_store_sk",
        ]
    ].dropna()
    ss = ss.merge(d1, left_on="ss_sold_date_sk", right_on="d1_date_sk")

    # Join ss with sr on (ticket_number, item_sk, customer_sk)
    j = ss.merge(
        sr,
        left_on=["ss_ticket_number", "ss_item_sk", "ss_customer_sk"],
        right_on=["sr_ticket_number", "sr_item_sk", "sr_customer_sk"],
    )

    # Join with store on ss_store_sk = s_store_sk
    store_cols = [
        "s_store_sk",
        "s_store_name",
        "s_company_id",
        "s_street_number",
        "s_street_name",
        "s_street_type",
        "s_suite_number",
        "s_city",
        "s_county",
        "s_state",
        "s_zip",
    ]
    j = j.merge(df_store[store_cols], left_on="ss_store_sk", right_on="s_store_sk")

    # Compute bucket indicators via torch
    sr_t = torch.as_tensor(j["sr_returned_date_sk"].to_cupy(), dtype=torch.int64)
    ss_t = torch.as_tensor(j["ss_sold_date_sk"].to_cupy(), dtype=torch.int64)
    b30, b60, b90, b120, bgt = _query_core(sr_t, ss_t)

    agg_df = cudf.DataFrame(
        {
            "s_store_name": j["s_store_name"].reset_index(drop=True),
            "s_company_id": j["s_company_id"].reset_index(drop=True),
            "s_street_number": j["s_street_number"].reset_index(drop=True),
            "s_street_name": j["s_street_name"].reset_index(drop=True),
            "s_street_type": j["s_street_type"].reset_index(drop=True),
            "s_suite_number": j["s_suite_number"].reset_index(drop=True),
            "s_city": j["s_city"].reset_index(drop=True),
            "s_county": j["s_county"].reset_index(drop=True),
            "s_state": j["s_state"].reset_index(drop=True),
            "s_zip": j["s_zip"].reset_index(drop=True),
            "30 days": cudf.Series(b30),
            "31-60 days": cudf.Series(b60),
            "61-90 days": cudf.Series(b90),
            "91-120 days": cudf.Series(b120),
            ">120 days": cudf.Series(bgt),
        }
    )

    group_keys = [
        "s_store_name",
        "s_company_id",
        "s_street_number",
        "s_street_name",
        "s_street_type",
        "s_suite_number",
        "s_city",
        "s_county",
        "s_state",
        "s_zip",
    ]

    grouped = (
        agg_df.groupby(group_keys, dropna=False)
        .agg(
            {
                "30 days": "sum",
                "31-60 days": "sum",
                "61-90 days": "sum",
                "91-120 days": "sum",
                ">120 days": "sum",
            }
        )
        .reset_index()
    )

    grouped = grouped.sort_values(by=group_keys).head(100).reset_index(drop=True)

    out_cols = group_keys + ["30 days", "31-60 days", "61-90 days", "91-120 days", ">120 days"]
    return grouped[out_cols]
