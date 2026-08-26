import torch
import cudf
import pandas as pd


def _query_core(
    cs_sales_price: torch.Tensor,
    cr_refunded_cash: torch.Tensor,
    d_date_days: torch.Tensor,
    w_state_ids: torch.Tensor,
    i_item_ids: torch.Tensor,
    cutoff_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    net = cs_sales_price - cr_refunded_cash
    before_mask = d_date_days < cutoff_days
    after_mask = ~before_mask

    sales_before_vals = torch.where(before_mask, net, torch.zeros_like(net))
    sales_after_vals = torch.where(after_mask, net, torch.zeros_like(net))

    n_items = i_item_ids.max().item() + 1 if i_item_ids.numel() > 0 else 1
    combo_key = w_state_ids.to(torch.int64) * (int(n_items) + 1) + i_item_ids.to(torch.int64)

    unique_keys, inverse = torch.unique(combo_key, return_inverse=True)
    n_groups = unique_keys.numel()

    sum_before = torch.zeros(n_groups, dtype=net.dtype, device=net.device)
    sum_after = torch.zeros(n_groups, dtype=net.dtype, device=net.device)
    sum_before.scatter_add_(0, inverse, sales_before_vals)
    sum_after.scatter_add_(0, inverse, sales_after_vals)

    out_w_state = unique_keys // (int(n_items) + 1)
    out_i_item = unique_keys % (int(n_items) + 1)

    return out_w_state.to(torch.int64), out_i_item.to(torch.int64), sum_before, sum_after


def run_query(
    tables: dict[str, cudf.DataFrame],
    price_lo: float = 0.99,
    price_hi: float = 1.49,
    date_lo: str = "2000-02-10",
    date_hi: str = "2000-04-10",
    cutoff_date: str = "2000-03-11",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT w_state, i_item_id,
                SUM(CASE WHEN d_date < '2000-03-11' THEN cs_sales_price - COALESCE(cr_refunded_cash,0) ELSE 0 END) AS sales_before,
                SUM(CASE WHEN d_date >= '2000-03-11' THEN cs_sales_price - COALESCE(cr_refunded_cash,0) ELSE 0 END) AS sales_after
         FROM catalog_sales LEFT OUTER JOIN catalog_returns
            ON cs_order_number = cr_order_number AND cs_item_sk = cr_item_sk,
              warehouse, item, date_dim
         WHERE i_current_price BETWEEN 0.99 AND 1.49
           AND i_item_sk = cs_item_sk
           AND cs_warehouse_sk = w_warehouse_sk
           AND cs_sold_date_sk = d_date_sk
           AND d_date BETWEEN '2000-02-10' AND '2000-04-10'
         GROUP BY w_state, i_item_id
         ORDER BY w_state, i_item_id LIMIT 100;
    Description: TPC-DS Q40-style query computing sales before/after a cutoff date for filtered items, joined to warehouse/date.
    Params:
        price_lo, price_hi (float): item price range filter.
        date_lo, date_hi (str): d_date filter range.
        cutoff_date (str): split date for before/after sums.
        limit (int): row limit.
    """
    df_cs = tables["catalog_sales"]
    df_cr = tables["catalog_returns"]
    df_wh = tables["warehouse"]
    df_item = tables["item"]
    df_dd = tables["date_dim"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)
    cutoff_days = int(pd.to_datetime(cutoff_date).timestamp() // 86400)

    dd = df_dd[["d_date_sk", "d_date"]].copy()
    dd["d_date_days"] = (dd["d_date"].astype("int64") // 86400).astype("int32")
    dd = dd[(dd["d_date_days"] >= date_lo_days) & (dd["d_date_days"] <= date_hi_days)]
    dd = dd[["d_date_sk", "d_date_days"]]

    it = df_item[(df_item["i_current_price"] >= price_lo) & (df_item["i_current_price"] <= price_hi)]
    it = it[["i_item_sk", "i_item_id"]]

    cs = df_cs[["cs_order_number", "cs_item_sk", "cs_warehouse_sk", "cs_sold_date_sk", "cs_sales_price"]]
    cr = df_cr[["cr_order_number", "cr_item_sk", "cr_refunded_cash"]]
    joined = cs.merge(
        cr,
        how="left",
        left_on=["cs_order_number", "cs_item_sk"],
        right_on=["cr_order_number", "cr_item_sk"],
    )

    joined = joined.merge(dd, left_on="cs_sold_date_sk", right_on="d_date_sk")
    joined = joined.merge(it, left_on="cs_item_sk", right_on="i_item_sk")
    joined = joined.merge(
        df_wh[["w_warehouse_sk", "w_state"]],
        left_on="cs_warehouse_sk",
        right_on="w_warehouse_sk",
    )

    w_state_cat = joined["w_state"].astype("category")
    i_item_cat = joined["i_item_id"].astype("category")
    w_state_codes = w_state_cat.cat.codes.astype("int32")
    i_item_codes = i_item_cat.cat.codes.astype("int32")

    w_state_categories = w_state_cat.cat.categories
    i_item_categories = i_item_cat.cat.categories

    # COALESCE cr_refunded_cash to 0; also coerce cs_sales_price NaNs to 0 defensively
    cr_cash = joined["cr_refunded_cash"].fillna(0.0).astype("float64")
    cs_price = joined["cs_sales_price"].fillna(0.0).astype("float64")

    cs_sales_price_t = torch.as_tensor(cs_price.to_cupy(), dtype=torch.float64)
    cr_cash_t = torch.as_tensor(cr_cash.to_cupy(), dtype=torch.float64)
    d_date_days_t = torch.as_tensor(joined["d_date_days"].to_cupy(), dtype=torch.int32)
    w_state_t = torch.as_tensor(w_state_codes.to_cupy(), dtype=torch.int32)
    i_item_t = torch.as_tensor(i_item_codes.to_cupy(), dtype=torch.int32)

    # Replace any residual NaN/Inf to be safe
    cs_sales_price_t = torch.nan_to_num(cs_sales_price_t, nan=0.0, posinf=0.0, neginf=0.0)
    cr_cash_t = torch.nan_to_num(cr_cash_t, nan=0.0, posinf=0.0, neginf=0.0)

    out_w_state_ids, out_i_item_ids, sum_before, sum_after = _query_core(
        cs_sales_price_t,
        cr_cash_t,
        d_date_days_t,
        w_state_t,
        i_item_t,
        cutoff_days,
    )

    # Clean any NaNs in aggregates (shouldn't occur after nan_to_num, but defensive)
    sum_before = torch.nan_to_num(sum_before, nan=0.0, posinf=0.0, neginf=0.0)
    sum_after = torch.nan_to_num(sum_after, nan=0.0, posinf=0.0, neginf=0.0)

    res = cudf.DataFrame({
        "w_state_id": out_w_state_ids,
        "i_item_id_id": out_i_item_ids,
        "sales_before": sum_before,
        "sales_after": sum_after,
    })

    w_state_lookup = cudf.Series(w_state_categories).reset_index(drop=True)
    i_item_lookup = cudf.Series(i_item_categories).reset_index(drop=True)

    res["w_state"] = w_state_lookup.iloc[res["w_state_id"].to_pandas()].reset_index(drop=True)
    res["i_item_id"] = i_item_lookup.iloc[res["i_item_id_id"].to_pandas()].reset_index(drop=True)

    res = res[["w_state", "i_item_id", "sales_before", "sales_after"]]
    res = res.sort_values(["w_state", "i_item_id"]).head(limit).reset_index(drop=True)
    return res
