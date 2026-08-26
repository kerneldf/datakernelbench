import torch
import cudf
import pandas as pd


def _query_core(
    profit: torch.Tensor,
    profit_loss: torch.Tensor,
) -> torch.Tensor:
    """Compute net profit = profit - profit_loss (post-aggregation)."""
    return profit - profit_loss


def _aggregate_channel(
    union_df: cudf.DataFrame,
    valid_dates: cudf.DataFrame,
    dim_df: cudf.DataFrame,
    dim_sk_col: str,
    dim_id_col: str,
    union_sk_col: str,
    channel_label: str,
    id_prefix: str,
) -> cudf.DataFrame:
    """Join with dates and dimension, group by id, compute sums and (profit - profit_loss)."""
    j1 = union_df.merge(valid_dates, left_on="date_sk", right_on="d_date_sk")
    j2 = j1.merge(dim_df[[dim_sk_col, dim_id_col]], left_on=union_sk_col, right_on=dim_sk_col)
    grouped = (
        j2.groupby(dim_id_col)
        .agg({"sales_price": "sum", "profit": "sum", "return_amt": "sum", "net_loss": "sum"})
        .reset_index()
    )

    profit_t = _query_core(
        torch.as_tensor(grouped["profit"].astype("float64").to_cupy(), dtype=torch.float64),
        torch.as_tensor(grouped["net_loss"].astype("float64").to_cupy(), dtype=torch.float64),
    )

    n = len(grouped)
    return cudf.DataFrame(
        {
            "channel": cudf.Series([channel_label] * n, dtype="object"),
            "id": (id_prefix + grouped[dim_id_col].astype("str")).astype("object"),
            "sales": grouped["sales_price"].astype("float64"),
            "returns_": grouped["return_amt"].astype("float64"),
            "profit": cudf.Series(profit_t, dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "2000-08-23",
    date_hi: str = "2000-09-06",
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q5 - Sales/returns rollup across store, catalog, and web channels.
    Description: For each channel (store/catalog/web), aggregates sales, returns,
                 and (profit - profit_loss) within a date range, then computes a
                 ROLLUP(channel, id) producing per-id, per-channel, and grand totals.
    Params:
        date_lo (str): inclusive lower bound for d_date.
        date_hi (str): inclusive upper bound for d_date.
    """
    df_store_sales = tables["store_sales"]
    df_store_returns = tables["store_returns"]
    df_catalog_sales = tables["catalog_sales"]
    df_catalog_returns = tables["catalog_returns"]
    df_web_sales = tables["web_sales"]
    df_web_returns = tables["web_returns"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_catalog_page = tables["catalog_page"]
    df_web_site = tables["web_site"]

    lo = pd.to_datetime(date_lo)
    hi = pd.to_datetime(date_hi)
    valid_dates = df_date_dim[
        (df_date_dim["d_date"] >= lo) & (df_date_dim["d_date"] <= hi)
    ][["d_date_sk"]]

    # ---------- STORE channel ----------
    ss = cudf.DataFrame({
        "store_sk": df_store_sales["ss_store_sk"],
        "date_sk": df_store_sales["ss_sold_date_sk"],
        "sales_price": df_store_sales["ss_ext_sales_price"].astype("float64"),
        "profit": df_store_sales["ss_net_profit"].astype("float64"),
        "return_amt": cudf.Series([0.0] * len(df_store_sales), dtype="float64"),
        "net_loss": cudf.Series([0.0] * len(df_store_sales), dtype="float64"),
    })
    sr = cudf.DataFrame({
        "store_sk": df_store_returns["sr_store_sk"],
        "date_sk": df_store_returns["sr_returned_date_sk"],
        "sales_price": cudf.Series([0.0] * len(df_store_returns), dtype="float64"),
        "profit": cudf.Series([0.0] * len(df_store_returns), dtype="float64"),
        "return_amt": df_store_returns["sr_return_amt"].astype("float64"),
        "net_loss": df_store_returns["sr_net_loss"].astype("float64"),
    })
    store_union = cudf.concat([ss, sr], ignore_index=True)
    ssr = _aggregate_channel(
        store_union, valid_dates, df_store,
        "s_store_sk", "s_store_id", "store_sk",
        "store channel", "store",
    )

    # ---------- CATALOG channel ----------
    cs = cudf.DataFrame({
        "page_sk": df_catalog_sales["cs_catalog_page_sk"],
        "date_sk": df_catalog_sales["cs_sold_date_sk"],
        "sales_price": df_catalog_sales["cs_ext_sales_price"].astype("float64"),
        "profit": df_catalog_sales["cs_net_profit"].astype("float64"),
        "return_amt": cudf.Series([0.0] * len(df_catalog_sales), dtype="float64"),
        "net_loss": cudf.Series([0.0] * len(df_catalog_sales), dtype="float64"),
    })
    cr = cudf.DataFrame({
        "page_sk": df_catalog_returns["cr_catalog_page_sk"],
        "date_sk": df_catalog_returns["cr_returned_date_sk"],
        "sales_price": cudf.Series([0.0] * len(df_catalog_returns), dtype="float64"),
        "profit": cudf.Series([0.0] * len(df_catalog_returns), dtype="float64"),
        "return_amt": df_catalog_returns["cr_return_amount"].astype("float64"),
        "net_loss": df_catalog_returns["cr_net_loss"].astype("float64"),
    })
    catalog_union = cudf.concat([cs, cr], ignore_index=True)
    csr = _aggregate_channel(
        catalog_union, valid_dates, df_catalog_page,
        "cp_catalog_page_sk", "cp_catalog_page_id", "page_sk",
        "catalog channel", "catalog_page",
    )

    # ---------- WEB channel ----------
    ws = cudf.DataFrame({
        "wsr_web_site_sk": df_web_sales["ws_web_site_sk"],
        "date_sk": df_web_sales["ws_sold_date_sk"],
        "sales_price": df_web_sales["ws_ext_sales_price"].astype("float64"),
        "profit": df_web_sales["ws_net_profit"].astype("float64"),
        "return_amt": cudf.Series([0.0] * len(df_web_sales), dtype="float64"),
        "net_loss": cudf.Series([0.0] * len(df_web_sales), dtype="float64"),
    })
    wr_join = df_web_returns.merge(
        df_web_sales[["ws_item_sk", "ws_order_number", "ws_web_site_sk"]],
        left_on=["wr_item_sk", "wr_order_number"],
        right_on=["ws_item_sk", "ws_order_number"],
        how="left",
    )
    wr_proj = cudf.DataFrame({
        "wsr_web_site_sk": wr_join["ws_web_site_sk"],
        "date_sk": wr_join["wr_returned_date_sk"],
        "sales_price": cudf.Series([0.0] * len(wr_join), dtype="float64"),
        "profit": cudf.Series([0.0] * len(wr_join), dtype="float64"),
        "return_amt": wr_join["wr_return_amt"].astype("float64"),
        "net_loss": wr_join["wr_net_loss"].astype("float64"),
    })
    web_union = cudf.concat([ws, wr_proj], ignore_index=True)
    web_union = web_union.dropna(subset=["wsr_web_site_sk"])
    wsr = _aggregate_channel(
        web_union, valid_dates, df_web_site,
        "web_site_sk", "web_site_id", "wsr_web_site_sk",
        "web channel", "web_site",
    )

    # ---------- Union all three channels ----------
    x = cudf.concat([ssr, csr, wsr], ignore_index=True)

    # ---------- ROLLUP(channel, id) ----------
    lvl0 = (
        x.groupby(["channel", "id"])
        .agg({"sales": "sum", "returns_": "sum", "profit": "sum"})
        .reset_index()
    )

    lvl1 = (
        x.groupby(["channel"])
        .agg({"sales": "sum", "returns_": "sum", "profit": "sum"})
        .reset_index()
    )
    lvl1["id"] = cudf.Series([None] * len(lvl1), dtype="object")
    lvl1 = lvl1[["channel", "id", "sales", "returns_", "profit"]]

    grand_sales = float(x["sales"].sum())
    grand_returns = float(x["returns_"].sum())
    grand_profit = float(x["profit"].sum())
    lvl2 = cudf.DataFrame({
        "channel": cudf.Series([None], dtype="object"),
        "id": cudf.Series([None], dtype="object"),
        "sales": cudf.Series([grand_sales], dtype="float64"),
        "returns_": cudf.Series([grand_returns], dtype="float64"),
        "profit": cudf.Series([grand_profit], dtype="float64"),
    })

    result = cudf.concat([lvl0, lvl1, lvl2], ignore_index=True)

    # ORDER BY channel NULLS FIRST, id NULLS FIRST, LIMIT 100 -- emulate via pandas
    pdf = result.to_pandas()
    pdf = pdf.sort_values(
        by=["channel", "id"],
        ascending=[True, True],
        na_position="first",
        kind="mergesort",
    ).head(100).reset_index(drop=True)

    return cudf.from_pandas(pdf)
