```python
import torch
import cudf
import pandas as pd
from typing import Tuple


def _agg2(keys, v1, v2):
    dev = v1.device
    if keys.numel() == 0:
        return (torch.empty(0, dtype=torch.int64, device=dev),
                torch.empty(0, dtype=torch.float64, device=dev),
                torch.empty(0, dtype=torch.float64, device=dev))
    uk, inv = torch.unique(keys.to(torch.int64), return_inverse=True)
    n = uk.numel()
    s1 = torch.zeros(n, dtype=torch.float64, device=dev)
    s2 = torch.zeros(n, dtype=torch.float64, device=dev)
    s1.scatter_add_(0, inv, v1.to(torch.float64))
    s2.scatter_add_(0, inv, v2.to(torch.float64))
    return uk, s1, s2


def _ljoin(lk, rk, rv1, rv2):
    n = lk.numel()
    o1 = torch.zeros(n, dtype=torch.float64, device=lk.device)
    o2 = torch.zeros(n, dtype=torch.float64, device=lk.device)
    if rk.numel() == 0 or n == 0:
        return o1, o2
    srk, sidx = torch.sort(rk)
    pos = torch.clamp(torch.searchsorted(srk, lk), max=srk.numel() - 1)
    m = srk[pos] == lk
    si = sidx[pos]
    return torch.where(m, rv1[si], o1), torch.where(m, rv2[si], o2)


def _query_core(
    ss_store_sk: torch.Tensor, ss_ext_sales_price: torch.Tensor, ss_net_profit: torch.Tensor,
    sr_store_sk: torch.Tensor, sr_return_amt: torch.Tensor, sr_net_loss: torch.Tensor,
    cs_call_center_sk: torch.Tensor, cs_ext_sales_price: torch.Tensor, cs_net_profit: torch.Tensor,
    cr_call_center_sk: torch.Tensor, cr_return_amount: torch.Tensor, cr_net_loss: torch.Tensor,
    ws_web_page_sk: torch.Tensor, ws_ext_sales_price: torch.Tensor, ws_net_profit: torch.Tensor,
    wr_web_page_sk: torch.Tensor, wr_return_amt: torch.Tensor, wr_net_loss: torch.Tensor,
    top_n: int = 100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = ss_ext_sales_price.device

    ssk, ss_s, ss_p = _agg2(ss_store_sk, ss_ext_sales_price, ss_net_profit)
    srk, sr_r, sr_l = _agg2(sr_store_sk, sr_return_amt, sr_net_loss)
    s_r, s_l = _ljoin(ssk, srk, sr_r, sr_l)
    s_id, s_sales, s_ret, s_prof = ssk, ss_s, s_r, ss_p - s_l

    csk, cs_s, cs_p = _agg2(cs_call_center_sk, cs_ext_sales_price, cs_net_profit)
    crk, cr_r, cr_l = _agg2(cr_call_center_sk, cr_return_amount, cr_net_loss)
    if csk.numel() > 0 and crk.numel() > 0:
        a = torch.arange(csk.numel(), device=dev).repeat_interleave(crk.numel())
        b = torch.arange(crk.numel(), device=dev).repeat(csk.numel())
        c_id, c_sales, c_ret, c_prof = csk[a], cs_s[a], cr_r[b], cs_p[a] - cr_l[b]
    else:
        c_id = torch.empty(0, dtype=torch.int64, device=dev)
        c_sales = torch.empty(0, dtype=torch.float64, device=dev)
        c_ret = torch.empty(0, dtype=torch.float64, device=dev)
        c_prof = torch.empty(0, dtype=torch.float64, device=dev)

    wsk, ws_s, ws_p = _agg2(ws_web_page_sk, ws_ext_sales_price, ws_net_profit)
    wrk, wr_r, wr_l = _agg2(wr_web_page_sk, wr_return_amt, wr_net_loss)
    w_r, w_l = _ljoin(wsk, wrk, wr_r, wr_l)
    w_id, w_sales, w_ret, w_prof = wsk, ws_s, w_r, ws_p - w_l

    ns, nc, nw = s_id.numel(), c_id.numel(), w_id.numel()
    ch = torch.cat([torch.zeros(ns, dtype=torch.int64, device=dev),
                    torch.ones(nc, dtype=torch.int64, device=dev),
                    torch.full((nw,), 2, dtype=torch.int64, device=dev)])
    ids = torch.cat([s_id, c_id, w_id])
    sales = torch.cat([s_sales, c_sales, w_sales])
    rets = torch.cat([s_ret, c_ret, w_ret])
    prof = torch.cat([s_prof, c_prof, w_prof])

    out_ch, out_id, out_s, out_r, out_p, out_cN, out_iN = [], [], [], [], [], [], []

    if ch.numel() > 0:
        key2 = torch.stack([ch, ids], dim=1)
        up, iv = torch.unique(key2, dim=0, return_inverse=True)
        n0 = up.shape[0]
        Ls = torch.zeros(n0, dtype=torch.float64, device=dev)
        Lr = torch.zeros(n0, dtype=torch.float64, device=dev)
        Lp = torch.zeros(n0, dtype=torch.float64, device=dev)
        Ls.scatter_add_(0, iv, sales); Lr.scatter_add_(0, iv, rets); Lp.scatter_add_(0, iv, prof)
        out_ch.append(up[:, 0]); out_id.append(up[:, 1])
        out_s.append(Ls); out_r.append(Lr); out_p.append(Lp)
        out_cN.append(torch.zeros(n0, dtype=torch.bool, device=dev))
        out_iN.append(torch.zeros(n0, dtype=torch.bool, device=dev))

        uc, iv1 = torch.unique(ch, return_inverse=True)
        n1 = uc.numel()
        L1s = torch.zeros(n1, dtype=torch.float64, device=dev)
        L1r = torch.zeros(n1, dtype=torch.float64, device=dev)
        L1p = torch.zeros(n1, dtype=torch.float64, device=dev)
        L1s.scatter_add_(0, iv1, sales); L1r.scatter_add_(0, iv1, rets); L1p.scatter_add_(0, iv1, prof)
        out_ch.append(uc); out_id.append(torch.zeros(n1, dtype=torch.int64, device=dev))
        out_s.append(L1s); out_r.append(L1r); out_p.append(L1p)
        out_cN.append(torch.zeros(n1, dtype=torch.bool, device=dev))
        out_iN.append(torch.ones(n1, dtype=torch.bool, device=dev))

    out_ch.append(torch.zeros(1, dtype=torch.int64, device=dev))
    out_id.append(torch.zeros(1, dtype=torch.int64, device=dev))
    out_s.append(sales.sum().reshape(1) if sales.numel() > 0 else torch.zeros(1, dtype=torch.float64, device=dev))
    out_r.append(rets.sum().reshape(1) if rets.numel() > 0 else torch.zeros(1, dtype=torch.float64, device=dev))
    out_p.append(prof.sum().reshape(1) if prof.numel() > 0 else torch.zeros(1, dtype=torch.float64, device=dev))
    out_cN.append(torch.ones(1, dtype=torch.bool, device=dev))
    out_iN.append(torch.ones(1, dtype=torch.bool, device=dev))

    a_ch = torch.cat(out_ch); a_id = torch.cat(out_id); a_s = torch.cat(out_s)
    a_r = torch.cat(out_r); a_p = torch.cat(out_p)
    a_cN = torch.cat(out_cN); a_iN = torch.cat(out_iN)

    o = torch.argsort(-a_r, stable=True)
    a_ch, a_id, a_s, a_r, a_p, a_cN, a_iN = a_ch[o], a_id[o], a_s[o], a_r[o], a_p[o], a_cN[o], a_iN[o]
    o = torch.argsort(a_id, stable=True)
    a_ch, a_id, a_s, a_r, a_p, a_cN, a_iN = a_ch[o], a_id[o], a_s[o], a_r[o], a_p[o], a_cN[o], a_iN[o]
    o = torch.argsort((~a_iN).to(torch.int64), stable=True)
    a_ch, a_id, a_s, a_r, a_p, a_cN, a_iN = a_ch[o], a_id[o], a_s[o], a_r[o], a_p[o], a_cN[o], a_iN[o]
    o = torch.argsort(a_ch, stable=True)
    a_ch, a_id, a_s, a_r, a_p, a_cN, a_iN = a_ch[o], a_id[o], a_s[o], a_r[o], a_p[o], a_cN[o], a_iN[o]
    o = torch.argsort((~a_cN).to(torch.int64), stable=True)
    a_ch, a_id, a_s, a_r, a_p, a_cN, a_iN = a_ch[o], a_id[o], a_s[o], a_r[o], a_p[o], a_cN[o], a_iN[o]

    k = min(top_n, a_ch.numel())
    return a_cN[:k], a_ch[:k], a_id[:k], a_iN[:k], a_s[:k], a_r[:k], a_p[:k]


def _filter_by_date(df: cudf.DataFrame, date_col: str, lo: int, hi: int) -> cudf.DataFrame:
    d = (df[date_col].astype("int64") // 86400).astype("int32")
    return df[(d >= lo) & (d <= hi)]


def _t(s, dtype=torch.float64):
    return torch.as_tensor(s.to_cupy(), dtype=dtype)


def run_query(
    tables: dict,
    date_lo: str = "2000-08-23",
    date_hi: str = "2000-09-22",
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q77 - per-channel (store/catalog/web) sales, returns, profit with ROLLUP(channel, id), top 100 ordered by channel NULLS FIRST, id NULLS FIRST, returns_ DESC.
    Description: Joins sales/returns with date_dim filtered to [date_lo, date_hi], aggregates per channel, unions, and applies ROLLUP + ordering + limit.
    Params: date_lo (str), date_hi (str): date range; top_n (int): row limit.
    """
    lo = int(pd.to_datetime(date_lo).timestamp() // 86400)
    hi = int(pd.to_datetime(date_hi).
