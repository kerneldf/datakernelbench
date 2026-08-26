import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    i_manager_id: torch.Tensor,
    d_moy: torch.Tensor,
    ss_sales_price: torch.Tensor,
    threshold: float,
    top_n: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mgr64 = i_manager_id.to(torch.int64)
    moy64 = d_moy.to(torch.int64)
    moy_max = 16
    composite = mgr64 * moy_max + moy64

    uniq, inv = torch.unique(composite, return_inverse=True)
    sums = torch.zeros(uniq.shape[0], dtype=torch.float64, device=ss_sales_price.device)
    sums.scatter_add_(0, inv, ss_sales_price.to(torch.float64))

    grp_mgr = (uniq // moy_max).to(torch.int64)

    uniq_mgr, mgr_inv = torch.unique(grp_mgr, return_inverse=True)
    cnt = torch.zeros(uniq_mgr.shape[0], dtype=torch.float64, device=sums.device)
    tot = torch.zeros(uniq_mgr.shape[0], dtype=torch.float64, device=sums.device)
    cnt.scatter_add_(0, mgr_inv, torch.ones_like(sums))
    tot.scatter_add_(0, mgr_inv, sums)
    avg_per_mgr = tot / cnt
    avg_monthly_sales = avg_per_mgr[mgr_inv]

    mask = (avg_monthly_sales > 0.0) & (
        (torch.abs(sums - avg_monthly_sales) / avg_monthly_sales) > threshold
    )

    out_mgr = grp_mgr[mask]
    out_sum = sums[mask]
    out_avg = avg_monthly_sales[mask]

    n = out_mgr.shape[0]
    if n == 0:
        return out_mgr, out_sum, out_avg

    idx = torch.argsort(out_sum, stable=True)
    out_mgr = out_mgr[idx]; out_sum = out_sum[idx]; out_avg = out_avg[idx]
    idx = torch.argsort(out_avg, stable=True)
    out_mgr = out_mgr[idx]; out_sum = out_sum[idx]; out_avg = out_avg[idx]
    idx = torch.argsort(out_mgr, stable=True)
    out_mgr = out_mgr[idx]; out_sum = out_sum[idx]; out_avg = out_avg[idx]

    k = min(top_n, out_mgr.shape[0])
    return out_mgr[:k], out_sum[:k], out_avg[:k]


def run_query(
    tables: dict[str, cudf.DataFrame],
    month_seq_lo: int = 1200,
    month_seq_hi: int = 1211,
    threshold: float = 0.1,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q63 — manager_id sales vs partition average.
    Description: Joins store_sales, item, date_dim, store; filters items by
                 disjunctive category/class/brand; groups by (i_manager_id, d_moy);
                 computes window avg by manager; filters relative deviation > 0.1;
                 returns top 100 ordered.
    Params:
      month_seq_lo (int): inclusive d_month_seq lower bound.
      month_seq_hi (int): inclusive d_month_seq upper bound.
      threshold (float): relative deviation threshold.
      top_n (int): row limit.
    """
    df_store_sales = tables["store_sales"]
    df_item = tables["item"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]

    cats1 = ["Books", "Children", "Electronics"]
    cls1 = ["personal", "portable", "reference", "self-help"]
    brd1 = ["scholaramalgamalg #14", "scholaramalgamalg #7", "exportiunivamalg #9", "scholaramalgamalg #9"]
    cats2 = ["Women", "Music", "Men"]
    cls2 = ["accessories", "classical", "fragrances", "pants"]
    brd2 = ["amalgimporto #1", "edu packscholar #1", "exportiimporto #1", "importoamalg #1"]

    item = df_item[["i_item_sk", "i_category", "i_class", "i_brand", "i_manager_id"]]
    cat = item["i_category"]
    cls = item["i_class"]
    brd = item["i_brand"]
    g1 = cat.isin(cats1) & cls.isin(cls1) & brd.isin(brd1)
    g2 = cat.isin(cats2) & cls.isin(cls2) & brd.isin(brd2)
    item_f = item[(g1 | g2).fillna(False)][["i_item_sk", "i_manager_id"]]

    # Drop nulls in keys to ensure valid join
    item_f = item_f.dropna(subset=["i_item_sk", "i_manager_id"])

    date_f = df_date_dim[
        (df_date_dim["d_month_seq"] >= month_seq_lo)
        & (df_date_dim["d_month_seq"] <= month_seq_hi)
    ][["d_date_sk", "d_moy"]].dropna(subset=["d_date_sk", "d_moy"])

    store_f = df_store[["s_store_sk"]].dropna(subset=["s_store_sk"])

    ss = df_store_sales[["ss_item_sk", "ss_sold_date_sk", "ss_store_sk", "ss_sales_price"]].dropna()

    j1 = ss.merge(item_f, left_on="ss_item_sk", right_on="i_item_sk")
    j2 = j1.merge(date_f, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j3 = j2.merge(store_f, left_on="ss_store_sk", right_on="s_store_sk")

    mgr_t = torch.as_tensor(j3["i_manager_id"].astype("int64").to_cupy(), dtype=torch.int64)
    moy_t = torch.as_tensor(j3["d_moy"].astype("int64").to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(j3["ss_sales_price"].astype("float64").to_cupy(), dtype=torch.float64)

    mgr_o, sum_o, avg_o = _query_core(mgr_t, moy_t, price_t, threshold, top_n)

    return cudf.DataFrame({
        "i_manager_id": mgr_o.to(torch.int64),
        "sum_sales": sum_o,
        "avg_monthly_sales": avg_o,
    })
