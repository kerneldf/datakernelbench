import torch
import cudf
import cupy as cp
import pandas as pd
from typing import Tuple


def _query_core(
    ss_store_sk: torch.Tensor,
    ss_item_sk: torch.Tensor,
    ss_sales_price: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-(store, item) revenue and per-store average revenue.
    """
    pair = torch.stack([ss_store_sk, ss_item_sk], dim=1)
    uniq_pair, inv = torch.unique(pair, dim=0, return_inverse=True)

    revenue = torch.zeros(uniq_pair.shape[0], dtype=ss_sales_price.dtype, device=ss_sales_price.device)
    revenue.scatter_add_(0, inv, ss_sales_price)

    store_keys = uniq_pair[:, 0]
    item_keys = uniq_pair[:, 1]

    uniq_store, inv_store = torch.unique(store_keys, return_inverse=True)
    sum_rev = torch.zeros(uniq_store.shape[0], dtype=revenue.dtype, device=revenue.device)
    cnt_rev = torch.zeros(uniq_store.shape[0], dtype=revenue.dtype, device=revenue.device)
    sum_rev.scatter_add_(0, inv_store, revenue)
    cnt_rev.scatter_add_(0, inv_store, torch.ones_like(revenue))
    ave = sum_rev / cnt_rev

    return store_keys, item_keys, revenue, uniq_store, ave


def _t2cp(t: torch.Tensor) -> cp.ndarray:
    return cp.from_dlpack(torch.utils.dlpack.to_dlpack(t.contiguous()))


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_month_seq_lo: int = 1176,
    d_month_seq_hi: int = 1187,
    revenue_factor: float = 0.1,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT s_store_name, i_item_desc, sc.revenue, i_current_price, i_wholesale_cost, i_brand
         FROM store, item,
              (SELECT ss_store_sk, avg(revenue) AS ave
               FROM (SELECT ss_store_sk, ss_item_sk, sum(ss_sales_price) AS revenue
                     FROM store_sales, date_dim
                     WHERE ss_sold_date_sk = d_date_sk
                       AND d_month_seq BETWEEN 1176 AND 1176+11
                     GROUP BY ss_store_sk, ss_item_sk) sa
               GROUP BY ss_store_sk) sb,
              (SELECT ss_store_sk, ss_item_sk, sum(ss_sales_price) AS revenue
               FROM store_sales, date_dim
               WHERE ss_sold_date_sk = d_date_sk
                 AND d_month_seq BETWEEN 1176 AND 1176+11
               GROUP BY ss_store_sk, ss_item_sk) sc
         WHERE sb.ss_store_sk = sc.ss_store_sk
           AND sc.revenue <= 0.1 * sb.ave
           AND s_store_sk = sc.ss_store_sk
           AND i_item_sk = sc.ss_item_sk
         ORDER BY s_store_name NULLS FIRST, i_item_desc NULLS FIRST LIMIT 100;

    Description: TPC-DS Q65 — items in stores whose revenue is <= 10% of store's average item revenue.
    Params:
      d_month_seq_lo (int): inclusive lower bound for d_month_seq.
      d_month_seq_hi (int): inclusive upper bound for d_month_seq.
      revenue_factor (float): multiplier on store-average revenue threshold.
      top_n (int): row limit.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_item = tables["item"]

    dd = df_date_dim[
        (df_date_dim["d_month_seq"] >= d_month_seq_lo)
        & (df_date_dim["d_month_seq"] <= d_month_seq_hi)
    ][["d_date_sk"]]

    ss_cols = df_store_sales[["ss_sold_date_sk", "ss_store_sk", "ss_item_sk", "ss_sales_price"]]
    ss_joined = ss_cols.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss_joined = ss_joined.dropna(subset=["ss_store_sk", "ss_item_sk", "ss_sales_price"])

    ss_store_sk_t = torch.as_tensor(ss_joined["ss_store_sk"].astype("int64").to_cupy())
    ss_item_sk_t = torch.as_tensor(ss_joined["ss_item_sk"].astype("int64").to_cupy())
    ss_price_t = torch.as_tensor(ss_joined["ss_sales_price"].astype("float64").to_cupy())

    store_keys_t, item_keys_t, revenue_t, uniq_store_t, ave_t = _query_core(
        ss_store_sk_t, ss_item_sk_t, ss_price_t
    )

    df_sc = cudf.DataFrame({
        "ss_store_sk": _t2cp(store_keys_t),
        "ss_item_sk": _t2cp(item_keys_t),
        "revenue": _t2cp(revenue_t),
    })
    df_sb = cudf.DataFrame({
        "ss_store_sk": _t2cp(uniq_store_t),
        "ave": _t2cp(ave_t),
    })

    sc_sb = df_sc.merge(df_sb, on="ss_store_sk")
    sc_sb = sc_sb[sc_sb["revenue"] <= revenue_factor * sc_sb["ave"]]

    store_proj = df_store[["s_store_sk", "s_store_name"]]
    joined = sc_sb.merge(store_proj, left_on="ss_store_sk", right_on="s_store_sk")

    item_proj = df_item[["i_item_sk", "i_item_desc", "i_current_price", "i_wholesale_cost", "i_brand"]]
    joined = joined.merge(item_proj, left_on="ss_item_sk", right_on="i_item_sk")

    result = joined[[
        "s_store_name",
        "i_item_desc",
        "revenue",
        "i_current_price",
        "i_wholesale_cost",
        "i_brand",
    ]]

    result = result.sort_values(
        by=["s_store_name", "i_item_desc"],
        na_position="first",
    ).head(top_n).reset_index(drop=True)

    return result
