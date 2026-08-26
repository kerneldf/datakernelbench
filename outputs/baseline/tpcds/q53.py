import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    manufact_id: torch.Tensor,
    d_qoy: torch.Tensor,
    sales_price: torch.Tensor,
    deviation_threshold: float,
    top_n: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Group by (i_manufact_id, d_qoy), summing sales_price.
    qoy_max = int(d_qoy.max().item()) + 1
    m64 = manufact_id.to(torch.int64)
    q64 = d_qoy.to(torch.int64)
    combined = m64 * qoy_max + q64
    unique_combined, inv = torch.unique(combined, return_inverse=True)

    n_groups = unique_combined.shape[0]
    sum_sales = torch.zeros(n_groups, dtype=torch.float64, device=sales_price.device)
    sum_sales.scatter_add_(0, inv, sales_price.to(torch.float64))

    grp_manufact = (unique_combined // qoy_max).to(torch.int64)

    # Window: avg(sum_sales) OVER (PARTITION BY i_manufact_id)
    unique_m, inv_m = torch.unique(grp_manufact, return_inverse=True)
    n_m = unique_m.shape[0]
    sum_per_m = torch.zeros(n_m, dtype=torch.float64, device=sales_price.device)
    cnt_per_m = torch.zeros(n_m, dtype=torch.float64, device=sales_price.device)
    sum_per_m.scatter_add_(0, inv_m, sum_sales)
    cnt_per_m.scatter_add_(0, inv_m, torch.ones_like(sum_sales))
    avg_per_m = sum_per_m / cnt_per_m
    avg_quarterly = avg_per_m[inv_m]

    # Filter: avg > 0 AND abs(sum - avg)/avg > threshold
    mask = (avg_quarterly > 0.0) & (
        torch.abs(sum_sales - avg_quarterly) / avg_quarterly > deviation_threshold
    )

    m_out = grp_manufact[mask].to(torch.int64)
    s_out = sum_sales[mask]
    a_out = avg_quarterly[mask]

    # Stable lexicographic sort: sort by lowest priority first.
    idx = torch.argsort(m_out, stable=True)
    m_out = m_out[idx]; s_out = s_out[idx]; a_out = a_out[idx]
    idx = torch.argsort(s_out, stable=True)
    m_out = m_out[idx]; s_out = s_out[idx]; a_out = a_out[idx]
    idx = torch.argsort(a_out, stable=True)
    m_out = m_out[idx]; s_out = s_out[idx]; a_out = a_out[idx]

    k = min(top_n, m_out.shape[0])
    return m_out[:k].to(torch.int32), s_out[:k], a_out[:k]


def run_query(
    tables: dict[str, cudf.DataFrame],
    month_seq_start: int = 1200,
    month_seq_end: int = 1211,
    deviation_threshold: float = 0.1,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT * FROM (SELECT i_manufact_id, sum(ss_sales_price) sum_sales,
         avg(sum(ss_sales_price)) OVER (PARTITION BY i_manufact_id) avg_quarterly_sales
         FROM item, store_sales, date_dim, store
         WHERE ss_item_sk = i_item_sk AND ss_sold_date_sk = d_date_sk AND ss_store_sk = s_store_sk
           AND d_month_seq IN (1200..1211)
           AND ((i_category IN ('Books','Children','Electronics')
                 AND i_class IN ('personal','portable','reference','self-help')
                 AND i_brand IN ('scholaramalgamalg #14','scholaramalgamalg #7',
                                 'exportiunivamalg #9','scholaramalgamalg #9'))
             OR (i_category IN ('Women','Music','Men')
                 AND i_class IN ('accessories','classical','fragrances','pants')
                 AND i_brand IN ('amalgimporto #1','edu packscholar #1',
                                 'exportiimporto #1','importoamalg #1')))
         GROUP BY i_manufact_id, d_qoy) tmp1
         WHERE CASE WHEN avg_quarterly_sales > 0
                    THEN ABS(sum_sales - avg_quarterly_sales)/avg_quarterly_sales
                    ELSE NULL END > 0.1
         ORDER BY avg_quarterly_sales, sum_sales, i_manufact_id LIMIT 100;
    Description: TPC-DS Q53 — finds manufacturers whose quarterly sales deviate
                 significantly from their per-manufacturer average.
    Params:
      month_seq_start/month_seq_end (int): inclusive d_month_seq range.
      deviation_threshold (float): relative deviation threshold.
      top_n (int): LIMIT count.
    """
    df_item = tables["item"]
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]

    cats_a = ["Books", "Children", "Electronics"]
    cls_a = ["personal", "portable", "reference", "self-help"]
    brs_a = [
        "scholaramalgamalg #14",
        "scholaramalgamalg #7",
        "exportiunivamalg #9",
        "scholaramalgamalg #9",
    ]
    cats_b = ["Women", "Music", "Men"]
    cls_b = ["accessories", "classical", "fragrances", "pants"]
    brs_b = [
        "amalgimporto #1",
        "edu packscholar #1",
        "exportiimporto #1",
        "importoamalg #1",
    ]

    branch_a = (
        df_item["i_category"].isin(cats_a)
        & df_item["i_class"].isin(cls_a)
        & df_item["i_brand"].isin(brs_a)
    )
    branch_b = (
        df_item["i_category"].isin(cats_b)
        & df_item["i_class"].isin(cls_b)
        & df_item["i_brand"].isin(brs_b)
    )
    item_f = df_item[branch_a | branch_b][["i_item_sk", "i_manufact_id"]]

    date_f = df_date_dim[
        (df_date_dim["d_month_seq"] >= month_seq_start)
        & (df_date_dim["d_month_seq"] <= month_seq_end)
    ][["d_date_sk", "d_qoy"]]

    store_f = df_store[["s_store_sk"]]

    ss = df_store_sales[
        ["ss_item_sk", "ss_sold_date_sk", "ss_store_sk", "ss_sales_price"]
    ].dropna()

    j1 = ss.merge(item_f, left_on="ss_item_sk", right_on="i_item_sk")
    j2 = j1.merge(date_f, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j3 = j2.merge(store_f, left_on="ss_store_sk", right_on="s_store_sk")

    manufact_t = torch.as_tensor(j3["i_manufact_id"].astype("int64").to_cupy(), dtype=torch.int64)
    qoy_t = torch.as_tensor(j3["d_qoy"].astype("int64").to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(j3["ss_sales_price"].astype("float64").to_cupy(), dtype=torch.float64)

    m_out, s_out, a_out = _query_core(
        manufact_t, qoy_t, price_t, float(deviation_threshold), int(top_n)
    )

    return cudf.DataFrame(
        {
            "i_manufact_id": m_out,
            "sum_sales": s_out,
            "avg_quarterly_sales": a_out,
        }
    )
