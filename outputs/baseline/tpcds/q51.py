import torch
import cudf
import pandas as pd
import numpy as np
from typing import Tuple


def _query_core(
    item_sk: torch.Tensor,
    d_date_days: torch.Tensor,
    web_sales: torch.Tensor,
    store_sales: torch.Tensor,
    web_valid: torch.Tensor,
    store_valid: torch.Tensor,
    top_n: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = item_sk.shape[0]
    if n == 0:
        empty_i = torch.empty(0, dtype=torch.int64, device=item_sk.device)
        empty_d = torch.empty(0, dtype=torch.int32, device=item_sk.device)
        empty_f = torch.empty(0, dtype=torch.float64, device=item_sk.device)
        empty_b = torch.empty(0, dtype=torch.bool, device=item_sk.device)
        return empty_i, empty_d, empty_f, empty_f, empty_f, empty_f, empty_b, empty_b

    order1 = torch.argsort(d_date_days, stable=True)
    item_sk_s1 = item_sk[order1]
    d_date_s1 = d_date_days[order1]
    web_s1 = web_sales[order1]
    store_s1 = store_sales[order1]
    wv_s1 = web_valid[order1]
    sv_s1 = store_valid[order1]

    order2 = torch.argsort(item_sk_s1, stable=True)
    item_sk_s = item_sk_s1[order2]
    d_date_s = d_date_s1[order2]
    web_s = web_s1[order2]
    store_s = store_s1[order2]
    wv_s = wv_s1[order2]
    sv_s = sv_s1[order2]

    NEG_INF = torch.finfo(torch.float64).min
    web_for_max = torch.where(wv_s, web_s, torch.full_like(web_s, NEG_INF))
    store_for_max = torch.where(sv_s, store_s, torch.full_like(store_s, NEG_INF))

    is_start = torch.zeros(n, dtype=torch.bool, device=item_sk.device)
    is_start[0] = True
    if n > 1:
        is_start[1:] = item_sk_s[1:] != item_sk_s[:-1]

    def segmented_cummax(values: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
        x = values.clone()
        seg_id = torch.cumsum(starts.to(torch.int64), dim=0)
        length = x.shape[0]
        step = 1
        while step < length:
            shifted = torch.full_like(x, NEG_INF)
            shifted_seg = torch.zeros_like(seg_id)
            shifted[step:] = x[:-step]
            shifted_seg[step:] = seg_id[:-step]
            same_seg = shifted_seg == seg_id
            candidate = torch.where(same_seg, shifted, torch.full_like(x, NEG_INF))
            x = torch.maximum(x, candidate)
            step *= 2
        return x

    web_cum = segmented_cummax(web_for_max, is_start)
    store_cum = segmented_cummax(store_for_max, is_start)

    threshold = NEG_INF / 2
    web_cum_valid = web_cum > threshold
    store_cum_valid = store_cum > threshold

    cmp_mask = web_cum_valid & store_cum_valid & (web_cum > store_cum)

    item_sk_f = item_sk_s[cmp_mask]
    d_date_f = d_date_s[cmp_mask]
    web_f = web_s[cmp_mask]
    store_f = store_s[cmp_mask]
    web_cum_f = web_cum[cmp_mask]
    store_cum_f = store_cum[cmp_mask]
    wv_f = wv_s[cmp_mask]
    sv_f = sv_s[cmp_mask]

    k = min(top_n, item_sk_f.shape[0])
    return (
        item_sk_f[:k],
        d_date_f[:k],
        web_f[:k],
        store_f[:k],
        web_cum_f[:k],
        store_cum_f[:k],
        wv_f[:k],
        sv_f[:k],
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_month_seq_lo: int = 1200,
    d_month_seq_hi: int = 1211,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q51 - cumulative web vs store sales comparison.
    Description: Computes per-(item, date) cumulative sales for web and store channels,
    full-outer-joins them, computes cumulative max of each over time per item, filters
    rows where web_cumulative > store_cumulative, and returns top N ordered by
    (item_sk, d_date).
    Params:
      d_month_seq_lo (int): lower bound for d_month_seq (inclusive).
      d_month_seq_hi (int): upper bound for d_month_seq (inclusive).
      top_n (int): LIMIT.
    """
    df_web_sales = tables["web_sales"]
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]

    dd = df_date_dim[
        (df_date_dim["d_month_seq"] >= d_month_seq_lo)
        & (df_date_dim["d_month_seq"] <= d_month_seq_hi)
    ][["d_date_sk", "d_date"]].copy()
    dd["d_date_days"] = (dd["d_date"].astype("int64") // 86400).astype("int32")
    dd_keys = dd[["d_date_sk", "d_date_days"]]

    # WEB CTE
    ws = df_web_sales[df_web_sales["ws_item_sk"].notnull()][
        ["ws_sold_date_sk", "ws_item_sk", "ws_sales_price"]
    ]
    web_joined = ws.merge(dd_keys, left_on="ws_sold_date_sk", right_on="d_date_sk")
    web_grouped = (
        web_joined.groupby(["ws_item_sk", "d_date_days"], as_index=False)["ws_sales_price"]
        .sum()
        .rename(columns={"ws_item_sk": "item_sk", "ws_sales_price": "sum_price"})
    )
    web_grouped = web_grouped.sort_values(["item_sk", "d_date_days"]).reset_index(drop=True)
    web_grouped["web_sales"] = (
        web_grouped.groupby("item_sk")["sum_price"].cumsum().astype("float64")
    )
    web_v1_cudf = web_grouped[["item_sk", "d_date_days", "web_sales"]].astype({
        "item_sk": "int64",
        "d_date_days": "int32",
        "web_sales": "float64",
    })

    # STORE CTE
    ss = df_store_sales[df_store_sales["ss_item_sk"].notnull()][
        ["ss_sold_date_sk", "ss_item_sk", "ss_sales_price"]
    ]
    store_joined = ss.merge(dd_keys, left_on="ss_sold_date_sk", right_on="d_date_sk")
    store_grouped = (
        store_joined.groupby(["ss_item_sk", "d_date_days"], as_index=False)["ss_sales_price"]
        .sum()
        .rename(columns={"ss_item_sk": "item_sk", "ss_sales_price": "sum_price"})
    )
    store_grouped = store_grouped.sort_values(["item_sk", "d_date_days"]).reset_index(drop=True)
    store_grouped["store_sales"] = (
        store_grouped.groupby("item_sk")["sum_price"].cumsum().astype("float64")
    )
    store_v1_cudf = store_grouped[["item_sk", "d_date_days", "store_sales"]].astype({
        "item_sk": "int64",
        "d_date_days": "int32",
        "store_sales": "float64",
    })

    # FULL OUTER JOIN on host using pandas for reliable outer-merge semantics.
    web_pd = web_v1_cudf.to_pandas()
    store_pd = store_v1_cudf.to_pandas()

    joined_pd = pd.merge(
        web_pd, store_pd, on=["item_sk", "d_date_days"], how="outer"
    ).reset_index(drop=True)

    SENTINEL = -1.0e308
    item_sk_np = joined_pd["item_sk"].astype("int64").to_numpy()
    d_date_np = joined_pd["d_date_days"].astype("int32").to_numpy()
    web_np = joined_pd["web_sales"].astype("float64").to_numpy()
    store_np = joined_pd["store_sales"].astype("float64").to_numpy()

    web_valid_np = ~np.isnan(web_np)
    store_valid_np = ~np.isnan(store_np)
    web_np = np.where(web_valid_np, web_np, 0.0)
    store_np = np.where(store_valid_np, store_np, 0.0)

    item_sk_t = torch.as_tensor(item_sk_np, dtype=torch.int64).cuda()
    d_date_t = torch.as_tensor(d_date_np, dtype=torch.int32).cuda()
    web_t = torch.as_tensor(web_np, dtype=torch.float64).cuda()
    store_t = torch.as_tensor(store_np, dtype=torch.float64).cuda()
    web_valid_t = torch.as_tensor(web_valid_np, dtype=torch.bool).cuda()
    store_valid_t = torch.as_tensor(store_valid_np, dtype=torch.bool).cuda()

    (
        item_sk_out,
        d_date_out,
        web_out,
        store_out,
        web_cum_out,
        store_cum_out,
        web_valid_out,
        store_valid_out,
    ) = _query_core(
        item_sk_t,
        d_date_t,
        web_t,
        store_t,
        web_valid_t,
        store_valid_t,
        top_n,
    )

    item_sk_series = cudf.Series(item_sk_out, dtype="int64")

    d_date_int64 = cudf.Series(d_date_out, dtype="int64") * 86400
    d_date_series = d_date_int64.astype("datetime64[s]")

    web_sales_series = cudf.Series(web_out, dtype="float64")
    web_valid_cu = cudf.Series(web_valid_out, dtype="bool")
    web_sales_series = web_sales_series.mask(~web_valid_cu)

    store_sales_series = cudf.Series(store_out, dtype="float64")
    store_valid_cu = cudf.Series(store_valid_out, dtype="bool")
    store_sales_series = store_sales_series.mask(~store_valid_cu)

    web_cum_series = cudf.Series(web_cum_out, dtype="float64")
    store_cum_series = cudf.Series(store_cum_out, dtype="float64")

    return cudf.DataFrame({
        "item_sk": item_sk_series,
        "d_date": d_date_series,
        "web_sales": web_sales_series,
        "store_sales": store_sales_series,
        "web_cumulative": web_cum_series,
        "store_cumulative": store_cum_series,
    })
