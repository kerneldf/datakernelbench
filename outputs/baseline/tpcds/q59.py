import torch
import cudf
from typing import Tuple


def _query_core(
    ss_store_sk: torch.Tensor,
    d_week_seq: torch.Tensor,
    d_day_name_code: torch.Tensor,
    ss_sales_price: torch.Tensor,
) -> Tuple[
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    LARGE = torch.tensor(1 << 32, dtype=torch.int64, device=ss_store_sk.device)
    gkey = d_week_seq.to(torch.int64) * LARGE + ss_store_sk.to(torch.int64)

    uniq, inv = torch.unique(gkey, return_inverse=True)
    n_groups = uniq.numel()

    # Replace NaN prices with 0 so they don't propagate (matches SQL SUM ignoring NULLs).
    safe_price = torch.where(
        torch.isnan(ss_sales_price),
        torch.zeros_like(ss_sales_price),
        ss_sales_price,
    )

    sums = torch.zeros((7, n_groups), dtype=safe_price.dtype, device=safe_price.device)
    for d in range(7):
        mask = d_day_name_code == d
        if mask.any():
            sums[d].scatter_add_(0, inv[mask], safe_price[mask])

    g_week = (uniq // LARGE).to(torch.int64)
    g_store = (uniq - g_week * LARGE).to(torch.int64)

    return g_week, g_store, sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6]


def run_query(
    tables: dict,
    d_month_seq_lo: int = 1212,
    d_month_seq_hi: int = 1223,
    d_month_seq_lo2: int = 1224,
    d_month_seq_hi2: int = 1235,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q59 year-over-year weekly sales ratios per store and day-of-week.
    Description: Builds CTE wss aggregating ss_sales_price per (week_seq, store_sk)
        split into 7 day-of-week sums. Joins to two date_dim windows (year-1 and
        year-2) without de-duplicating week_seq matches (mirroring DuckDB
        semantics, which yields duplicate rows for each date in the week),
        then computes ratios on s_store_id and d_week_seq1 = d_week_seq2 - 52.
    Params:
        d_month_seq_lo / d_month_seq_hi: month-seq range for the year-1 side.
        d_month_seq_lo2 / d_month_seq_hi2: month-seq range for the year-2 side.
        limit: top-N output rows.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]

    ss = df_store_sales[["ss_sold_date_sk", "ss_store_sk", "ss_sales_price"]].dropna(
        subset=["ss_sold_date_sk", "ss_store_sk"]
    )
    ss = ss.fillna({"ss_sales_price": 0.0})

    dd_full = df_date_dim[["d_date_sk", "d_week_seq", "d_day_name"]]
    cte_src = ss.merge(dd_full, left_on="ss_sold_date_sk", right_on="d_date_sk")

    day_lookup = cudf.DataFrame({
        "d_day_name": ["Sunday", "Monday", "Tuesday", "Wednesday",
                       "Thursday", "Friday", "Saturday"],
        "_day_code": cudf.Series([0, 1, 2, 3, 4, 5, 6], dtype="int32"),
    })
    cte_src["d_day_name"] = cte_src["d_day_name"].str.strip()
    cte_src = cte_src.merge(day_lookup, on="d_day_name", how="left")
    cte_src["_day_code"] = cte_src["_day_code"].fillna(-1).astype("int32")

    ss_store_sk_t = torch.as_tensor(cte_src["ss_store_sk"].astype("int64").to_cupy())
    d_week_seq_t = torch.as_tensor(cte_src["d_week_seq"].astype("int64").to_cupy())
    d_day_code_t = torch.as_tensor(cte_src["_day_code"].astype("int32").to_cupy())
    ss_price_t = torch.as_tensor(cte_src["ss_sales_price"].astype("float64").to_cupy())

    g_week, g_store, sun, mon, tue, wed, thu, fri, sat = _query_core(
        ss_store_sk_t, d_week_seq_t, d_day_code_t, ss_price_t,
    )

    wss = cudf.DataFrame({
        "d_week_seq": g_week,
        "ss_store_sk": g_store,
        "sun_sales": sun,
        "mon_sales": mon,
        "tue_sales": tue,
        "wed_sales": wed,
        "thu_sales": thu,
        "fri_sales": fri,
        "sat_sales": sat,
    })

    # Year-1 side: keep duplicates (no drop_duplicates) to match DuckDB semantics.
    dd_y1 = df_date_dim[
        (df_date_dim["d_month_seq"] >= d_month_seq_lo)
        & (df_date_dim["d_month_seq"] <= d_month_seq_hi)
    ][["d_week_seq"]]

    store_cols = df_store[["s_store_sk", "s_store_name", "s_store_id"]]
    y_join1 = wss.merge(store_cols, left_on="ss_store_sk", right_on="s_store_sk")
    y = y_join1.merge(dd_y1, on="d_week_seq")

    y = cudf.DataFrame({
        "s_store_name1": y["s_store_name"],
        "s_store_id1": y["s_store_id"],
        "d_week_seq1": y["d_week_seq"],
        "sun_sales1": y["sun_sales"],
        "mon_sales1": y["mon_sales"],
        "tue_sales1": y["tue_sales"],
        "wed_sales1": y["wed_sales"],
        "thu_sales1": y["thu_sales"],
        "fri_sales1": y["fri_sales"],
        "sat_sales1": y["sat_sales"],
    })

    dd_y2 = df_date_dim[
        (df_date_dim["d_month_seq"] >= d_month_seq_lo2)
        & (df_date_dim["d_month_seq"] <= d_month_seq_hi2)
    ][["d_week_seq"]]

    store_cols2 = df_store[["s_store_sk", "s_store_id"]]
    x_join1 = wss.merge(store_cols2, left_on="ss_store_sk", right_on="s_store_sk")
    x = x_join1.merge(dd_y2, on="d_week_seq")

    x = cudf.DataFrame({
        "s_store_id2": x["s_store_id"],
        "d_week_seq2": x["d_week_seq"],
        "sun_sales2": x["sun_sales"],
        "mon_sales2": x["mon_sales"],
        "tue_sales2": x["tue_sales"],
        "wed_sales2": x["wed_sales"],
        "thu_sales2": x["thu_sales"],
        "fri_sales2": x["fri_sales"],
        "sat_sales2": x["sat_sales"],
    })

    x["_join_week"] = x["d_week_seq2"] - 52

    joined = y.merge(
        x,
        left_on=["s_store_id1", "d_week_seq1"],
        right_on=["s_store_id2", "_join_week"],
    )

    out = cudf.DataFrame({
        "s_store_name1": joined["s_store_name1"],
        "s_store_id1": joined["s_store_id1"],
        "d_week_seq1": joined["d_week_seq1"],
        "sun_sales_ratio": joined["sun_sales1"] / joined["sun_sales2"],
        "mon_sales_ratio": joined["mon_sales1"] / joined["mon_sales2"],
        "tue_sales_ratio": joined["tue_sales1"] / joined["tue_sales2"],
        "wed_sales_ratio": joined["wed_sales1"] / joined["wed_sales2"],
        "thu_sales_ratio": joined["thu_sales1"] / joined["thu_sales2"],
        "fri_sales_ratio": joined["fri_sales1"] / joined["fri_sales2"],
        "sat_sales_ratio": joined["sat_sales1"] / joined["sat_sales2"],
    })

    out = out.sort_values(
        by=["s_store_name1", "s_store_id1", "d_week_seq1"],
        na_position="first",
    ).head(limit).reset_index(drop=True)

    return out
