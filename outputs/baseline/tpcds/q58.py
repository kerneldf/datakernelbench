import torch
import cudf
import pandas as pd


def _query_core(
    ss_item_rev: torch.Tensor,
    cs_item_rev: torch.Tensor,
    ws_item_rev: torch.Tensor,
    item_id_codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # BETWEEN filters: each rev within [0.9*other, 1.1*other] for the other two
    m = (
        (ss_item_rev >= 0.9 * cs_item_rev) & (ss_item_rev <= 1.1 * cs_item_rev) &
        (ss_item_rev >= 0.9 * ws_item_rev) & (ss_item_rev <= 1.1 * ws_item_rev) &
        (cs_item_rev >= 0.9 * ss_item_rev) & (cs_item_rev <= 1.1 * ss_item_rev) &
        (cs_item_rev >= 0.9 * ws_item_rev) & (cs_item_rev <= 1.1 * ws_item_rev) &
        (ws_item_rev >= 0.9 * ss_item_rev) & (ws_item_rev <= 1.1 * ss_item_rev) &
        (ws_item_rev >= 0.9 * cs_item_rev) & (ws_item_rev <= 1.1 * cs_item_rev)
    )

    ss = ss_item_rev[m]
    cs = cs_item_rev[m]
    ws = ws_item_rev[m]
    ids = item_id_codes[m]

    average = (ss + cs + ws) / 3.0
    ss_dev = ss / average * 100.0
    cs_dev = cs / average * 100.0
    ws_dev = ws / average * 100.0

    # Order by item_id ASC, ss_item_rev ASC, then take top 100
    # Use lexicographic: sort by ss first, then stable sort by id
    order1 = torch.argsort(ss, stable=True)
    ids_o = ids[order1]
    ss_o = ss[order1]
    cs_o = cs[order1]
    ws_o = ws[order1]
    avg_o = average[order1]
    ssd_o = ss_dev[order1]
    csd_o = cs_dev[order1]
    wsd_o = ws_dev[order1]

    order2 = torch.argsort(ids_o, stable=True)
    ids_f = ids_o[order2]
    ss_f = ss_o[order2]
    cs_f = cs_o[order2]
    ws_f = ws_o[order2]
    avg_f = avg_o[order2]
    ssd_f = ssd_o[order2]
    csd_f = csd_o[order2]
    wsd_f = wsd_o[order2]

    n = min(100, ids_f.shape[0])
    return (
        ids_f[:n], ss_f[:n], ssd_f[:n], cs_f[:n], csd_f[:n], ws_f[:n], wsd_f[:n], avg_f[:n],
        torch.arange(n, device=ids_f.device),
    )


def _agg_revenue(
    df_sales: cudf.DataFrame,
    sales_item_col: str,
    sales_date_col: str,
    sales_price_col: str,
    df_item: cudf.DataFrame,
    df_date_dim: cudf.DataFrame,
    valid_date_sks: cudf.Series,
    rev_alias: str,
) -> cudf.DataFrame:
    sales = df_sales[[sales_item_col, sales_date_col, sales_price_col]]
    sales = sales.merge(
        cudf.DataFrame({sales_date_col: valid_date_sks}),
        on=sales_date_col,
        how="inner",
    )
    sales = sales.merge(
        df_item[["i_item_sk", "i_item_id"]],
        left_on=sales_item_col,
        right_on="i_item_sk",
    )
    grouped = sales.groupby("i_item_id", as_index=False)[sales_price_col].sum()
    grouped = grouped.rename(columns={sales_price_col: rev_alias, "i_item_id": "item_id"})
    return grouped


def run_query(tables: dict[str, cudf.DataFrame], target_date: str = "2000-01-03") -> cudf.DataFrame:
    """
    SQL: TPC-DS Q58 - Compares item revenue across store, catalog, and web sales channels for a given week.
    Description: Computes per-item revenue (ss/cs/ws) for the week containing target_date, filters items
                 whose channel revenues are mutually within 10%, and returns top 100 ordered by item_id, ss_item_rev.
    Params: target_date (str): the date used to identify d_week_seq for filtering.
    """
    df_store_sales = tables["store_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_web_sales = tables["web_sales"]
    df_item = tables["item"]
    df_date_dim = tables["date_dim"]

    target_date_ts = pd.to_datetime(target_date)

    # Find d_week_seq for target_date
    dd = df_date_dim[["d_date", "d_date_sk", "d_week_seq"]]
    target_row = dd[dd["d_date"] == target_date_ts]
    week_seq_val = int(target_row["d_week_seq"].iloc[0])

    # Get all d_date_sk values in that week_seq
    valid_dates = dd[dd["d_week_seq"] == week_seq_val]
    valid_date_sks = valid_dates["d_date_sk"].reset_index(drop=True)

    # Compute per-channel revenue
    ss_rev = _agg_revenue(
        df_store_sales, "ss_item_sk", "ss_sold_date_sk", "ss_ext_sales_price",
        df_item, df_date_dim, valid_date_sks, "ss_item_rev",
    )
    cs_rev = _agg_revenue(
        df_catalog_sales, "cs_item_sk", "cs_sold_date_sk", "cs_ext_sales_price",
        df_item, df_date_dim, valid_date_sks, "cs_item_rev",
    )
    ws_rev = _agg_revenue(
        df_web_sales, "ws_item_sk", "ws_sold_date_sk", "ws_ext_sales_price",
        df_item, df_date_dim, valid_date_sks, "ws_item_rev",
    )

    # Inner join on item_id
    joined = ss_rev.merge(cs_rev, on="item_id", how="inner").merge(ws_rev, on="item_id", how="inner")

    if len(joined) == 0:
        return cudf.DataFrame({
            "item_id": cudf.Series([], dtype="object"),
            "ss_item_rev": cudf.Series([], dtype="float64"),
            "ss_dev": cudf.Series([], dtype="float64"),
            "cs_item_rev": cudf.Series([], dtype="float64"),
            "cs_dev": cudf.Series([], dtype="float64"),
            "ws_item_rev": cudf.Series([], dtype="float64"),
            "ws_dev": cudf.Series([], dtype="float64"),
            "average": cudf.Series([], dtype="float64"),
        })

    # Sort by item_id ascending up-front and then encode as codes for tensor sorting
    joined = joined.sort_values("item_id").reset_index(drop=True)
    item_id_series = joined["item_id"]
    # Codes preserve item_id sort order since we sorted joined
    item_id_codes = cudf.Series(range(len(joined)), dtype="int64")

    ss_t = torch.as_tensor(joined["ss_item_rev"].astype("float64").to_cupy(), dtype=torch.float64)
    cs_t = torch.as_tensor(joined["cs_item_rev"].astype("float64").to_cupy(), dtype=torch.float64)
    ws_t = torch.as_tensor(joined["ws_item_rev"].astype("float64").to_cupy(), dtype=torch.float64)
    code_t = torch.as_tensor(item_id_codes.to_cupy(), dtype=torch.int64)

    ids_idx, ss_o, ssd_o, cs_o, csd_o, ws_o, wsd_o, avg_o, _ = _query_core(
        ss_t, cs_t, ws_t, code_t
    )

    # Map codes back to item_id strings via gather
    ids_idx_cudf = cudf.Series(ids_idx.cpu().numpy())
    item_ids_out = item_id_series.iloc[ids_idx_cudf.to_pandas()].reset_index(drop=True)

    return cudf.DataFrame({
        "item_id": item_ids_out,
        "ss_item_rev": cudf.Series(ss_o),
        "ss_dev": cudf.Series(ssd_o),
        "cs_item_rev": cudf.Series(cs_o),
        "cs_dev": cudf.Series(csd_o),
        "ws_item_rev": cudf.Series(ws_o),
        "ws_dev": cudf.Series(wsd_o),
        "average": cudf.Series(avg_o),
    })
