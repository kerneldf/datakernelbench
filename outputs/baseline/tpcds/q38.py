import torch
import cudf
import pandas as pd


def _query_core(count_val: torch.Tensor) -> torch.Tensor:
    return count_val


def _build_distinct_triples(
    sales: cudf.DataFrame,
    sales_date_col: str,
    sales_cust_col: str,
    df_date_dim_filtered: cudf.DataFrame,
    df_customer: cudf.DataFrame,
) -> cudf.DataFrame:
    j1 = sales.merge(
        df_date_dim_filtered, left_on=sales_date_col, right_on="d_date_sk", how="inner"
    )
    j2 = j1.merge(
        df_customer, left_on=sales_cust_col, right_on="c_customer_sk", how="inner"
    )
    out = j2[["c_last_name", "c_first_name", "d_date"]].drop_duplicates(
        ignore_index=True
    )
    return out


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_month_seq_lo: int = 1200,
    d_month_seq_hi: int = 1211,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT count(*) FROM (
            SELECT DISTINCT c_last_name, c_first_name, d_date FROM store_sales, date_dim, customer
              WHERE ss_sold_date_sk = d_date_sk AND ss_customer_sk = c_customer_sk
                AND d_month_seq BETWEEN 1200 AND 1211
            INTERSECT
            SELECT DISTINCT c_last_name, c_first_name, d_date FROM catalog_sales, date_dim, customer
              WHERE cs_sold_date_sk = d_date_sk AND cs_bill_customer_sk = c_customer_sk
                AND d_month_seq BETWEEN 1200 AND 1211
            INTERSECT
            SELECT DISTINCT c_last_name, c_first_name, d_date FROM web_sales, date_dim, customer
              WHERE ws_sold_date_sk = d_date_sk AND ws_bill_customer_sk = c_customer_sk
                AND d_month_seq BETWEEN 1200 AND 1211
         ) hot_cust LIMIT 100;
    Description: Counts customers (by last/first name and date) that bought from store, catalog, AND web in a 12-month window.
    Params:
      d_month_seq_lo (int): lower bound for d_month_seq.
      d_month_seq_hi (int): upper bound for d_month_seq.
      limit (int): final LIMIT clause (applies to outer count rows, not the count value).
    """
    df_store_sales = tables["store_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]
    df_customer = tables["customer"]

    # Filter date_dim by month_seq range
    dd_mask = (df_date_dim["d_month_seq"] >= d_month_seq_lo) & (
        df_date_dim["d_month_seq"] <= d_month_seq_hi
    )
    df_dd_f = df_date_dim[dd_mask][["d_date_sk", "d_date"]].reset_index(drop=True)

    df_cust_sub = df_customer[
        ["c_customer_sk", "c_last_name", "c_first_name"]
    ].reset_index(drop=True)

    ss_trip = _build_distinct_triples(
        df_store_sales[["ss_sold_date_sk", "ss_customer_sk"]].dropna(),
        "ss_sold_date_sk",
        "ss_customer_sk",
        df_dd_f,
        df_cust_sub,
    )
    cs_trip = _build_distinct_triples(
        df_catalog_sales[["cs_sold_date_sk", "cs_bill_customer_sk"]].dropna(),
        "cs_sold_date_sk",
        "cs_bill_customer_sk",
        df_dd_f,
        df_cust_sub,
    )
    ws_trip = _build_distinct_triples(
        df_web_sales[["ws_sold_date_sk", "ws_bill_customer_sk"]].dropna(),
        "ws_sold_date_sk",
        "ws_bill_customer_sk",
        df_dd_f,
        df_cust_sub,
    )

    # INTERSECT via inner merges on the triple columns
    inter12 = ss_trip.merge(
        cs_trip, on=["c_last_name", "c_first_name", "d_date"], how="inner"
    ).drop_duplicates(ignore_index=True)
    inter123 = inter12.merge(
        ws_trip, on=["c_last_name", "c_first_name", "d_date"], how="inner"
    ).drop_duplicates(ignore_index=True)

    n = len(inter123)

    cnt_t = _query_core(torch.tensor([n], dtype=torch.int64))

    result = cudf.DataFrame({"count_star()": cnt_t})
    # LIMIT applies to outer rows (only 1 row exists), not the count value
    return result.head(limit)
