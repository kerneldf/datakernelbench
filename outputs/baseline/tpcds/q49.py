```python
import torch
import cudf
from typing import Tuple


def _rank_with_ties(vals: torch.Tensor) -> torch.Tensor:
    n = vals.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=vals.device)
    sv, si = torch.sort(vals, stable=True)
    pos = torch.arange(n, device=vals.device, dtype=torch.int64)
    isn = torch.ones(n, dtype=torch.bool, device=vals.device)
    if n > 1:
        isn[1:] = sv[1:] != sv[:-1]
    fp = torch.where(isn, pos, torch.full_like(pos, -1))
    fp = torch.cummax(fp, dim=0).values
    rs = fp + 1
    r = torch.empty(n, dtype=torch.int64, device=vals.device)
    r[si] = rs
    return r


def _compute_channel_core(
    item: torch.Tensor, ret_qty: torch.Tensor, sales_qty: torch.Tensor,
    ret_amt: torch.Tensor, sales_net_paid: torch.Tensor, rank_threshold: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    u, inv = torch.unique(item, return_inverse=True)
    n = u.numel()
    dev = item.device
    s_rq = torch.zeros(n, dtype=torch.float64, device=dev)
    s_q = torch.zeros(n, dtype=torch.float64, device=dev)
    s_ra = torch.zeros(n, dtype=torch.float64, device=dev)
    s_np = torch.zeros(n, dtype=torch.float64, device=dev)
    s_rq.scatter_add_(0, inv, ret_qty.to(torch.float64))
    s_q.scatter_add_(0, inv, sales_qty.to(torch.float64))
    s_ra.scatter_add_(0, inv, ret_amt.to(torch.float64))
    s_np.scatter_add_(0, inv, sales_net_paid.to(torch.float64))
    rr = s_rq / s_q
    cr = s_ra / s_np
    rrk = _rank_with_ties(rr)
    crk = _rank_with_ties(cr)
    m = (rrk <= rank_threshold) | (crk <= rank_threshold)
    return u[m], rr[m], rrk[m], crk[m]


def _query_core(
    cat_item: torch.Tensor, cat_rr: torch.Tensor, cat_rrank: torch.Tensor, cat_crank: torch.Tensor,
    str_item: torch.Tensor, str_rr: torch.Tensor, str_rrank: torch.Tensor, str_crank: torch.Tensor,
    web_item: torch.Tensor, web_rr: torch.Tensor, web_rrank: torch.Tensor, web_crank: torch.Tensor,
    limit: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cat_cid = torch.zeros(cat_item.numel(), dtype=torch.int64, device=cat_item.device)
    str_cid = torch.ones(str_item.numel(), dtype=torch.int64, device=str_item.device)
    web_cid = torch.full((web_item.numel(),), 2, dtype=torch.int64, device=web_item.device)

    channel_id = torch.cat([cat_cid, str_cid, web_cid])
    item = torch.cat([cat_item, str_item, web_item])
    return_ratio = torch.cat([cat_rr, str_rr, web_rr])
    return_rank = torch.cat([cat_rrank, str_rrank, web_rrank])
    currency_rank = torch.cat([cat_crank, str_crank, web_crank])

    n = item.numel()
    if n == 0:
        return channel_id, item, return_ratio, return_rank, currency_rank

    o = torch.argsort(item, stable=True)
    channel_id = channel_id[o]; item = item[o]; return_ratio = return_ratio[o]
    return_rank = return_rank[o]; currency_rank = currency_rank[o]
    o = torch.argsort(currency_rank, stable=True)
    channel_id = channel_id[o]; item = item[o]; return_ratio = return_ratio[o]
    return_rank = return_rank[o]; currency_rank = currency_rank[o]
    o = torch.argsort(return_rank, stable=True)
    channel_id = channel_id[o]; item = item[o]; return_ratio = return_ratio[o]
    return_rank = return_rank[o]; currency_rank = currency_rank[o]
    o = torch.argsort(channel_id, stable=True)
    channel_id = channel_id[o]; item = item[o]; return_ratio = return_ratio[o]
    return_rank = return_rank[o]; currency_rank = currency_rank[o]

    if item.numel() > 1:
        diff = (
            (channel_id[1:] != channel_id[:-1])
            | (item[1:] != item[:-1])
            | (return_ratio[1:] != return_ratio[:-1])
            | (return_rank[1:] != return_rank[:-1])
            | (currency_rank[1:] != currency_rank[:-1])
        )
        keep = torch.cat([torch.ones(1, dtype=torch.bool, device=item.device), diff])
        channel_id = channel_id[keep]; item = item[keep]; return_ratio = return_ratio[keep]
        return_rank = return_rank[keep]; currency_rank = currency_rank[keep]

    k = min(limit, item.numel())
    return channel_id[:k], item[:k], return_ratio[:k], return_rank[:k], currency_rank[:k]


def _process_channel(
    df_sales, df_returns, df_date_f,
    sales_order_col, sales_item_col, sales_qty_col, sales_net_paid_col,
    sales_net_profit_col, sales_date_col,
    ret_order_col, ret_item_col, ret_qty_col, ret_amt_col,
    return_amt_threshold, net_profit_threshold, net_paid_threshold,
    qty_threshold, rank_threshold,
):
    sales = df_sales[
        (df_sales[sales_net_profit_col] > net_profit_threshold)
        & (df_sales[sales_net_paid_col] > net_paid_threshold)
        & (df_sales[sales_qty_col] > qty_threshold)
    ]
    returns = df_returns[df_returns[ret_amt_col] > return_amt_threshold]
    sales = sales.merge(df_date_f, left_on=sales_date_col, right_on="d_date_sk")
    joined = sales.merge(
        returns,
        left_on=[sales_order_col, sales_item_col],
        right_on=[ret_order_col, ret_item_col],
        how="inner",
    )

    if len(joined) == 0:
        ei = torch.empty(0, dtype=torch.int64)
        ef = torch.empty(0, dtype=torch.float64)
        return ei, ef, ei.clone(), ei.clone()

    item_t = torch.as_tensor(joined[sales_item_col].astype("int64").to_cupy())
    rqt = torch.as_tensor(joined[ret_qty_col].fillna(0).astype("float64").to_cupy())
    sqt = torch.as_tensor(joined[sales_qty_col].astype("float64").to_cupy())
    rat = torch.as_tensor(joined[ret_amt_col].fillna(0).astype("float64").to_cupy())
    spt = torch.as_tensor(joined[sales_net_paid_col].astype("float64").to_cupy())
    return _compute_channel_core(item_t, rqt, sqt, rat, spt, rank_threshold)


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year: int = 2001,
    d_moy: int = 12,
    return_amt_threshold: float = 10000.0,
    net_profit_threshold: float = 1.0,
    net_paid_threshold: float = 0.0,
    qty_threshold: int = 0,
    rank_threshold: int = 10,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q49 — Top items across web, catalog, store channels by return_ratio and currency_ratio for a given (d_year, d_moy).
    Description: Per channel, joins sales with returns and filtered date_dim, groups by item, computes return_ratio and currency_ratio, ranks them, keeps items with either rank <= rank_threshold, UNIONs DISTINCT the channels, returns top `limit` rows ordered by (channel, return_rank, currency_rank, item).
    Params:
        d_year (int): year filter on date_dim.
        d_moy (int): month-of-year filter on date_dim.
        return_amt_threshold (float): minimum return amount per row.
        net_profit_threshold (float): minimum net profit per sale row.
        net_paid_threshold (float): minimum net paid per sale row.
        qty_threshold (int): minimum quantity per sale row.
        rank_threshold (int): rank cutoff to keep an item.
        limit (int): final LIMIT count.
    """
    df_date = tables["date_dim"]
    df_date_f = df_date[(df_date["d_year"] == d_year) & (df_date["d_moy"] == d_moy)][["d_date_sk"]]

    web_item, web_rr, web_rrank, web_crank = _process_channel(
        tables["web_sales"], tables["web_returns"], df_date_f,
        "ws_order_number", "ws_item_sk", "ws_quantity", "ws_net_paid",
        "ws_net_profit", "ws_sold_date_sk",
        "wr_order_number", "wr_item_sk", "wr_return_quantity", "wr_return_amt",
        return_amt_threshold, net_profit_threshold, net_paid_threshold,
        qty_threshold, rank_threshold,
    )
    cat_item, cat_rr, cat_rrank, cat_crank = _process_channel(
        tables["catalog_sales"], tables["catalog_returns"], df_date_f,
        "cs_order_number", "cs_item_sk", "cs_quantity", "cs_net_paid",
        "cs_net_profit", "cs_sold_date_sk",
        "cr_order_number", "cr_item_sk", "cr_return_quantity", "cr_return_amount",
        return_amt_threshold, net_profit_threshold, net_paid_threshold,
        qty_threshold, rank_threshold,
    )
    str_item, str_rr, str_rrank, str_crank = _process_channel(
        tables["store_sales"], tables["store_returns"], df_date_f,
        "ss_ticket_number", "ss_item_sk", "ss_quantity", "ss_net_paid",
        "ss_net_profit", "ss_sold_date_sk",
        "sr_ticket_number", "sr_item_sk", "sr_return_quantity", "sr_return_amt",
        return_amt_threshold, net_profit_threshold, net_paid_threshold,
        qty_threshold, rank_threshold,
    )

    cid_t, item_t, rr_t, rrank_t, crank_t = _query_core(
        cat_item, cat_rr, cat_rrank, cat_crank,
        str_item, str_rr, str_rrank, str_crank,
        web_item, web_rr, web_rrank, web_crank,
        limit,
    )

    cid_cpu = cid_t.cpu().numpy().tolist()
    channel_names = ["catalog", "store", "web"]
    channel_str = [channel_names
