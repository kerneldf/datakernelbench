```python
import torch
import cudf
import pandas as pd
from typing import Tuple, List


def _aggregate_channel(group_ids, sales, returns_, profit, num_groups):
    device = sales.device if sales.numel() > 0 else torch.device("cpu")
    sales_out = torch.zeros(num_groups, dtype=torch.float64, device=device)
    returns_out = torch.zeros(num_groups, dtype=torch.float64, device=device)
    profit_out = torch.zeros(num_groups, dtype=torch.float64, device=device)
    if num_groups > 0 and group_ids.numel() > 0:
        sales_out.scatter_add_(0, group_ids, sales)
        returns_out.scatter_add_(0, group_ids, returns_)
        profit_out.scatter_add_(0, group_ids, profit)
    return sales_out, returns_out, profit_out


def _query_core(
    s_gids: torch.Tensor, s_sales: torch.Tensor, s_returns: torch.Tensor, s_profit: torch.Tensor, s_n: int,
    c_gids: torch.Tensor, c_sales: torch.Tensor, c_returns: torch.Tensor, c_profit: torch.Tensor, c_n: int,
    w_gids: torch.Tensor, w_sales: torch.Tensor, w_returns: torch.Tensor, w_profit: torch.Tensor, w_n: int,
) -> Tuple[torch.Tensor, ...]:
    a, b, c = _aggregate_channel(s_gids, s_sales, s_returns, s_profit, s_n)
    d, e, f = _aggregate_channel(c_gids, c_sales, c_returns, c_profit, c_n)
    g, h, i = _aggregate_channel(w_gids, w_sales, w_returns, w_profit, w_n)
    return a, b, c, d, e, f, g, h, i


def _build_channel_inputs(
    sales_df, returns_df,
    s_item, s_order, s_date, s_chan_sk, s_promo, s_ext_price, s_net_profit,
    r_item, r_order, r_amt, r_loss,
    df_date_dim, df_promotion, df_item, df_channel,
    chan_sk_col, chan_id_col,
    date_lo_days, date_hi_days, item_price_lo, p_channel_tv_val,
):
    d_days = (df_date_dim["d_date"].astype("int64") // 86400).astype("int32")
    mask = (d_days >= date_lo_days) & (d_days <= date_hi_days)
    df_date_f = cudf.DataFrame({"d_date_sk": df_date_dim["d_date_sk"][mask].reset_index(drop=True)})

    promo_f = df_promotion[df_promotion["p_channel_tv"] == p_channel_tv_val][["p_promo_sk"]]
    item_f = df_item[df_item["i_current_price"] > item_price_lo][["i_item_sk"]]

    s = sales_df.merge(returns_df, left_on=[s_item, s_order], right_on=[r_item, r_order], how="left")
    s = s.merge(promo_f, left_on=s_promo, right_on="p_promo_sk")
    s = s.merge(df_date_f, left_on=s_date, right_on="d_date_sk")
    s = s.merge(item_f, left_on=s_item, right_on="i_item_sk")
    s = s.merge(df_channel[[chan_sk_col, chan_id_col]], left_on=s_chan_sk, right_on=chan_sk_col)

    if len(s) == 0:
        return (torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.float64),
                torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.float64), [])

    ret_amt = s[r_amt].fillna(0).astype("float64")
    ret_loss = s[r_loss].fillna(0).astype("float64")
    sales_v = s[s_ext_price].astype("float64")
    profit_v = s[s_net_profit].astype("float64") - ret_loss

    cat = s[chan_id_col].astype("category")
    gids = cat.cat.codes.astype("int64")
    cats = cat.cat.categories.to_pandas().tolist()

    return (
        torch.as_tensor(gids.to_cupy(), dtype=torch.int64),
        torch.as_tensor(sales_v.to_cupy(), dtype=torch.float64),
        torch.as_tensor(ret_amt.to_cupy(), dtype=torch.float64),
        torch.as_tensor(profit_v.to_cupy(), dtype=torch.float64),
        cats,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "2000-08-23",
    date_hi: str = "2000-09-22",
    item_price_lo: float = 50.0,
    p_channel_tv_val: str = "N",
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q5 — sales/returns/profit ROLLUP(channel, id) over store/catalog/web channels.
    Description: Filters by date range, item current price, and promotion channel TV. Aggregates
                 per (channel, id), rolls up to channel totals and a grand total. Sorted by
                 channel ASC NULLS FIRST, id ASC NULLS FIRST and limited to top_n.
    Params:
        date_lo (str): inclusive lower bound for d_date.
        date_hi (str): inclusive upper bound for d_date.
        item_price_lo (float): item current price lower bound (exclusive).
        p_channel_tv_val (str): promotion p_channel_tv filter value.
        top_n (int): row limit.
    """
    df_date_dim = tables["date_dim"]
    df_promotion = tables["promotion"]
    df_item = tables["item"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    s_gids, s_sales, s_returns, s_profit, s_cats = _build_channel_inputs(
        tables["store_sales"], tables["store_returns"],
        "ss_item_sk", "ss_ticket_number", "ss_sold_date_sk",
        "ss_store_sk", "ss_promo_sk", "ss_ext_sales_price", "ss_net_profit",
        "sr_item_sk", "sr_ticket_number", "sr_return_amt", "sr_net_loss",
        df_date_dim, df_promotion, df_item, tables["store"],
        "s_store_sk", "s_store_id",
        date_lo_days, date_hi_days, item_price_lo, p_channel_tv_val,
    )
    c_gids, c_sales, c_returns, c_profit, c_cats = _build_channel_inputs(
        tables["catalog_sales"], tables["catalog_returns"],
        "cs_item_sk", "cs_order_number", "cs_sold_date_sk",
        "cs_catalog_page_sk", "cs_promo_sk", "cs_ext_sales_price", "cs_net_profit",
        "cr_item_sk", "cr_order_number", "cr_return_amount", "cr_net_loss",
        df_date_dim, df_promotion, df_item, tables["catalog_page"],
        "cp_catalog_page_sk", "cp_catalog_page_id",
        date_lo_days, date_hi_days, item_price_lo, p_channel_tv_val,
    )
    w_gids, w_sales, w_returns, w_profit, w_cats = _build_channel_inputs(
        tables["web_sales"], tables["web_returns"],
        "ws_item_sk", "ws_order_number", "ws_sold_date_sk",
        "ws_web_site_sk", "ws_promo_sk", "ws_ext_sales_price", "ws_net_profit",
        "wr_item_sk", "wr_order_number", "wr_return_amt", "wr_net_loss",
        df_date_dim, df_promotion, df_item, tables["web_site"],
        "web_site_sk", "web_site_id",
        date_lo_days, date_hi_days, item_price_lo, p_channel_tv_val,
    )

    s_s, s_r, s_p, c_s, c_r, c_p, w_s, w_r, w_p = _query_core(
        s_gids, s_sales, s_returns, s_profit, len(s_cats),
        c_gids, c_sales, c_returns, c_profit, len(c_cats),
        w_gids, w_sales, w_returns, w_profit, len(w_cats),
    )

    channels: List = []
    ids: List = []
    sales_list: List[float] = []
    returns_list: List[float] = []
    profit_list: List[float] = []

    def _emit(channel_name, prefix, cats, sales_g, returns_g, profit_g):
        s_h = sales_g.cpu().tolist()
        r_h = returns_g.cpu().tolist()
        p_h = profit_g.cpu().tolist()
        ts = 0.0
        tr = 0.0
        tp = 0.0
        for i, cid in enumerate(cats):
            channels.append(channel_name)
            ids.append(prefix + str(cid))
            sales_list.append(s_h[i])
            returns_list.append(r_h[i])
            profit_list.append(p_h[i])
            ts += s_h[i]
            tr += r_h[i]
            tp += p_h[i]
        return ts, tr, tp

    s_tot = _emit("store channel", "store", s_cats, s_s, s_r, s_p)
    c_tot = _emit("catalog channel", "catalog_page", c_cats, c_s, c_r, c_p)
    w_tot = _emit("web channel", "web_site", w_cats, w_s, w_r, w_p)

    channels.extend(["store channel", "catalog channel", "web channel"])
    ids.extend([None, None, None])
    sales_list.extend([s_tot[0], c_tot[0], w_tot[0]])
    returns_list.extend([s_tot[1], c_tot[1], w_tot[1]])
    profit_list.extend([s_tot[2], c_tot[2], w_tot[2]])

    grand_s = s_tot[0] + c_tot[0] + w_tot[0]
    grand_r = s_tot[1] + c_tot[1] + w_tot[1]
    grand_p = s_tot[2] + c_tot[2] + w_tot[2]
    channels.append(None)
    ids.append(None)
    sales_list.append(grand_s)
    returns_list.append(grand_r)
    profit_list.append(grand_p)

    n = len(channels)
    indices = list(range(n))

    def sort_key(i):
        ch = channels[i]
        idv = ids[i]
        return (
            0 if ch is None else 1,
            ch if ch is not None else "",
            0 if idv is None else 1,
            idv if idv is not None else "",
        )

    indices.sort(key=sort_key)
    indices = indices[:top_n]

    out_channel = [channels[i] for i in indices]
    out_id = [ids[i] for i in indices]
    out_sales = [sales_list[i] for i in indices]
    out_returns = [returns_list[i] for i in indices]
    out_profit = [profit_list[i] for i in indices]

    return cudf.DataFrame({
        "channel": cudf.Series(out_channel, dtype="object"),
        "id": cudf.Series(out_id, dtype="object"),
        "sales": cudf.Series(out_sales, dtype="float64"),
        "returns_": cudf.Series(out_returns, dtype="float64"),
        "profit": cud
