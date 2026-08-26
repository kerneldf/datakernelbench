```python
import torch
import cudf
from typing import Tuple


def _encode_keys(k):
    a = k[:, 0].to(torch.int64)
    b = k[:, 1].to(torch.int64)
    c = k[:, 2].to(torch.int64)
    return a * 1000000 + b * 1000 + c


def _channel_aggregate(item_sk, quantity, list_price, cross_item_sks,
                       i_item_sk, i_brand_id, i_class_id, i_category_id, avg_sales):
    dev = item_sk.device
    empty_i = torch.empty(0, dtype=torch.int64, device=dev)
    empty_f = torch.empty(0, dtype=torch.float64, device=dev)
    if item_sk.numel() == 0 or cross_item_sks.numel() == 0:
        return empty_i, empty_i, empty_i, empty_f, empty_i
    cross_set = torch.unique(cross_item_sks)
    mask_in = torch.isin(item_sk, cross_set)
    item_sk_f = item_sk[mask_in]
    qty_f = quantity[mask_in]
    price_f = list_price[mask_in]
    if item_sk_f.numel() == 0:
        return empty_i, empty_i, empty_i, empty_f, empty_i
    amount = qty_f.to(torch.float64) * price_f.to(torch.float64)
    sort_idx = torch.argsort(i_item_sk)
    i_sk_sorted = i_item_sk[sort_idx]
    pos = torch.searchsorted(i_sk_sorted, item_sk_f)
    pos_clamped = torch.clamp(pos, max=i_sk_sorted.numel() - 1)
    valid = i_sk_sorted[pos_clamped] == item_sk_f
    orig_idx = sort_idx[pos_clamped]
    amount = amount[valid]
    orig_idx = orig_idx[valid]
    if orig_idx.numel() == 0:
        return empty_i, empty_i, empty_i, empty_f, empty_i
    brand = i_brand_id[orig_idx].to(torch.int64)
    klass = i_class_id[orig_idx].to(torch.int64)
    cat = i_category_id[orig_idx].to(torch.int64)
    keys = torch.stack([brand, klass, cat], dim=1)
    uniq_keys, inv = torch.unique(keys, dim=0, return_inverse=True)
    n_groups = uniq_keys.shape[0]
    sum_sales = torch.zeros(n_groups, dtype=torch.float64, device=dev)
    cnt = torch.zeros(n_groups, dtype=torch.int64, device=dev)
    sum_sales.scatter_add_(0, inv, amount)
    cnt.scatter_add_(0, inv, torch.ones_like(inv, dtype=torch.int64))
    keep = sum_sales > avg_sales
    return uniq_keys[keep, 0], uniq_keys[keep, 1], uniq_keys[keep, 2], sum_sales[keep], cnt[keep]


def _query_core(
    ss_brand_y: torch.Tensor, ss_class_y: torch.Tensor, ss_cat_y: torch.Tensor,
    cs_brand_y: torch.Tensor, cs_class_y: torch.Tensor, cs_cat_y: torch.Tensor,
    ws_brand_y: torch.Tensor, ws_class_y: torch.Tensor, ws_cat_y: torch.Tensor,
    avg_ss_q: torch.Tensor, avg_ss_p: torch.Tensor,
    avg_cs_q: torch.Tensor, avg_cs_p: torch.Tensor,
    avg_ws_q: torch.Tensor, avg_ws_p: torch.Tensor,
    ss_item_sk_m: torch.Tensor, ss_q_m: torch.Tensor, ss_p_m: torch.Tensor,
    cs_item_sk_m: torch.Tensor, cs_q_m: torch.Tensor, cs_p_m: torch.Tensor,
    ws_item_sk_m: torch.Tensor, ws_q_m: torch.Tensor, ws_p_m: torch.Tensor,
    i_item_sk: torch.Tensor, i_brand_id: torch.Tensor, i_class_id: torch.Tensor, i_category_id: torch.Tensor,
) -> Tuple[torch.Tensor, ...]:
    dev = i_item_sk.device

    def _stack(b, c, d):
        if b.numel() == 0:
            return torch.empty((0, 3), dtype=torch.int64, device=dev)
        return torch.unique(torch.stack([b.to(torch.int64), c.to(torch.int64), d.to(torch.int64)], dim=1), dim=0)

    ss_keys = _stack(ss_brand_y, ss_class_y, ss_cat_y)
    cs_keys = _stack(cs_brand_y, cs_class_y, cs_cat_y)
    ws_keys = _stack(ws_brand_y, ws_class_y, ws_cat_y)

    if ss_keys.numel() == 0 or cs_keys.numel() == 0 or ws_keys.numel() == 0:
        cross_keys = torch.empty((0, 3), dtype=torch.int64, device=dev)
    else:
        ss_e = _encode_keys(ss_keys)
        cs_e = _encode_keys(cs_keys)
        ws_e = _encode_keys(ws_keys)
        keep = torch.isin(ss_e, cs_e) & torch.isin(ss_e, ws_e)
        cross_keys = ss_keys[keep]

    item_keys = torch.stack([i_brand_id.to(torch.int64), i_class_id.to(torch.int64), i_category_id.to(torch.int64)], dim=1)
    item_enc = _encode_keys(item_keys)
    if cross_keys.numel() == 0:
        cross_item_sks = torch.empty(0, dtype=i_item_sk.dtype, device=dev)
    else:
        cross_enc = _encode_keys(cross_keys)
        item_in_cross = torch.isin(item_enc, cross_enc)
        cross_item_sks = i_item_sk[item_in_cross]

    parts = []
    for q, p in [(avg_ss_q, avg_ss_p), (avg_cs_q, avg_cs_p), (avg_ws_q, avg_ws_p)]:
        if q.numel() > 0:
            parts.append(q.to(torch.float64) * p.to(torch.float64))
    avg_sales_f = float(torch.cat(parts).mean().item()) if parts else 0.0

    sb, sc, sct, ssum, scnt = _channel_aggregate(ss_item_sk_m, ss_q_m, ss_p_m, cross_item_sks,
                                                 i_item_sk, i_brand_id, i_class_id, i_category_id, avg_sales_f)
    cb, cc, cct, csum, ccnt = _channel_aggregate(cs_item_sk_m, cs_q_m, cs_p_m, cross_item_sks,
                                                 i_item_sk, i_brand_id, i_class_id, i_category_id, avg_sales_f)
    wb, wc, wct, wsum, wcnt = _channel_aggregate(ws_item_sk_m, ws_q_m, ws_p_m, cross_item_sks,
                                                 i_item_sk, i_brand_id, i_class_id, i_category_id, avg_sales_f)
    return sb, sc, sct, ssum, scnt, cb, cc, cct, csum, ccnt, wb, wc, wct, wsum, wcnt


def _t_i64(s):
    if len(s) == 0:
        return torch.empty(0, dtype=torch.int64)
    return torch.as_tensor(s.astype("int64").to_cupy())


def _t_f64(s):
    if len(s) == 0:
        return torch.empty(0, dtype=torch.float64)
    return torch.as_tensor(s.astype("float64").to_cupy())


def run_query(
    tables: dict[str, cudf.DataFrame],
    year_lo: int = 1999,
    year_hi: int = 2001,
    target_year: int = 2001,
    target_moy: int = 11,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q14 — Cross-channel cross_items intersection over [year_lo,year_hi];
         per-channel grouped sum(qty*list_price), count(*) on month=target_moy,
         year=target_year, restricted to cross_items, HAVING sum > avg_sales
         (mean of all sales in window); ROLLUP over (channel, brand, class, category);
         ORDER BY channel, brand, class, category NULLS FIRST; LIMIT 100.
    Description: 4-level ROLLUP across cross-channel-filtered grouped sales with
                 a global avg gating predicate.
    Params:
        year_lo (int): lower year bound for window.
        year_hi (int): upper year bound for window.
        target_year (int): year of the per-channel monthly aggregation.
        target_moy (int): month-of-year filter.
        limit (int): row limit.
    """
    df_ss = tables["store_sales"]
    df_cs = tables["catalog_sales"]
    df_ws = tables["web_sales"]
    df_item = tables["item"]
    df_dd = tables["date_dim"]

    dd_year = df_dd[(df_dd["d_year"] >= year_lo) & (df_dd["d_year"] <= year_hi)][["d_date_sk"]]
    dd_target = df_dd[(df_dd["d_year"] == target_year) & (df_dd["d_moy"] == target_moy)][["d_date_sk"]]
    item_cols = df_item[["i_item_sk", "i_brand_id", "i_class_id", "i_category_id"]].dropna()

    def _year_keys(df_sales, item_col, date_col):
        s = df_sales[[item_col, date_col]].dropna()
        s = s.merge(dd_year, left_on=date_col, right_on="d_date_sk")
        s = s.merge(item_cols, left_on=item_col, right_on="i_item_sk")
        return s

    ss_y = _year_keys(df_ss, "ss_item_sk", "ss_sold_date_sk")
    cs_y = _year_keys(df_cs, "cs_item_sk", "cs_sold_date_sk")
    ws_y = _year_keys(df_ws, "ws_item_sk", "ws_sold_date_sk")

    def _avg_in(df_sales, date_col, qty_col, price_col):
        s = df_sales[[date_col, qty_col, price_col]].dropna()
        s = s.merge(dd_year, left_on=date_col, right_on="d_date_sk")
        return _t_f64(s[qty_col]), _t_f64(s[price_col])

    avg_ss_q, avg_ss_p = _avg_in(df_ss, "ss_sold_date_sk", "ss_quantity", "ss_list_price")
    avg_cs_q, avg_cs_p = _avg_in(df_cs, "cs_sold_date_sk", "cs_quantity", "cs_list_price")
    avg_ws_q, avg_ws_p = _avg_in(df_ws, "ws_sold_date_sk", "ws_quantity", "ws_list_price")

    def _month_in(df_sales, item_col, date_col, qty_col, price_col):
        s = df_sales[[item_col, date_col, qty_col, price_col]].dropna()
        s = s.merge(dd_target, left_on=date_col, right_on="d_date_sk")
        return _t_i64(s[item_col]),
