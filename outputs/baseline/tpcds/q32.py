import torch
import cudf
import pandas as pd

def _query_core(
    cs_item_sk: torch.Tensor,
    cs_sold_date_days: torch.Tensor,
    cs_ext_discount_amt: torch.Tensor,
    i_item_sk_filtered: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    threshold_mult: float,
) -> torch.Tensor:
    # Date range mask on catalog_sales
    date_mask = (cs_sold_date_days >= date_lo_days) & (cs_sold_date_days <= date_hi_days)

    # Subquery: For each item in i_item_sk_filtered, compute avg(cs_ext_discount_amt)
    # over catalog_sales rows where cs_item_sk == i_item_sk AND date in range.
    # Build per-item average via scatter-add.

    # Restrict catalog_sales to date range first
    cs_item_sk_d = cs_item_sk[date_mask]
    cs_disc_d = cs_ext_discount_amt[date_mask]

    # Membership of cs_item_sk_d in i_item_sk_filtered (manufact_id=977)
    # Use searchsorted on sorted i_item_sk_filtered
    sorted_items, _ = torch.sort(i_item_sk_filtered)
    n_items = sorted_items.numel()

    # Map each cs row's item to index in sorted_items, or -1 if absent
    idx = torch.searchsorted(sorted_items, cs_item_sk_d)
    idx_clamped = torch.clamp(idx, max=n_items - 1)
    in_set = (idx < n_items) & (sorted_items[idx_clamped] == cs_item_sk_d)

    # Compute per-item sum and count for the matched items
    matched_idx = idx_clamped[in_set]
    matched_disc = cs_disc_d[in_set].to(torch.float64)

    sum_per_item = torch.zeros(n_items, dtype=torch.float64, device=cs_item_sk.device)
    cnt_per_item = torch.zeros(n_items, dtype=torch.float64, device=cs_item_sk.device)
    sum_per_item.scatter_add_(0, matched_idx, matched_disc)
    cnt_per_item.scatter_add_(0, matched_idx, torch.ones_like(matched_disc))

    avg_per_item = torch.where(
        cnt_per_item > 0,
        sum_per_item / torch.clamp(cnt_per_item, min=1.0),
        torch.full_like(sum_per_item, float("inf")),
    )
    threshold_per_item = threshold_mult * avg_per_item  # per item threshold

    # Outer query: same join (catalog_sales x item x date_dim filtered)
    # For each matched row, compare cs_ext_discount_amt > threshold_per_item[item]
    outer_disc = matched_disc  # already filtered by date and item membership
    outer_thresh = threshold_per_item[matched_idx]

    sel = outer_disc > outer_thresh
    return torch.sum(outer_disc[sel])


def run_query(
    tables: dict[str, cudf.DataFrame],
    manufact_id: int = 977,
    date_lo: str = "2000-01-27",
    date_hi: str = "2000-04-26",
    threshold_mult: float = 1.3,
) -> float:
    """
    SQL: SELECT sum(cs_ext_discount_amt) AS "excess discount amount"
         FROM catalog_sales, item, date_dim
         WHERE i_manufact_id = 977
           AND i_item_sk = cs_item_sk
           AND d_date BETWEEN '2000-01-27' AND DATE '2000-04-26'
           AND d_date_sk = cs_sold_date_sk
           AND cs_ext_discount_amt > (
               SELECT 1.3 * avg(cs_ext_discount_amt)
               FROM catalog_sales, date_dim
               WHERE cs_item_sk = i_item_sk
                 AND d_date BETWEEN '2000-01-27' AND DATE '2000-04-26'
                 AND d_date_sk = cs_sold_date_sk)
         LIMIT 100;
    Description: TPC-DS Q92 - excess discount amount for items by a specific manufacturer
                 vs. their per-item average discount in a date window.
    Params:
      manufact_id (int): manufacturer id filter for items.
      date_lo (str): lower bound date (inclusive).
      date_hi (str): upper bound date (inclusive).
      threshold_mult (float): multiplier on per-item avg discount.
    """
    df_cs = tables["catalog_sales"]
    df_item = tables["item"]
    df_date = tables["date_dim"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Filter date_dim by date range
    d_date_days = (df_date["d_date"].astype("int64") // 86400).astype("int64")
    date_mask = (d_date_days >= date_lo_days) & (d_date_days <= date_hi_days)
    df_date_f = df_date[date_mask][["d_date_sk"]]

    # Filter items by manufact_id
    df_item_f = df_item[df_item["i_manufact_id"] == manufact_id][["i_item_sk"]]

    # Join catalog_sales with date_dim on cs_sold_date_sk = d_date_sk
    cs_cols = df_cs[["cs_item_sk", "cs_sold_date_sk", "cs_ext_discount_amt"]]
    cs_dated = cs_cols.merge(
        df_date_f, left_on="cs_sold_date_sk", right_on="d_date_sk", how="inner"
    )

    cs_item_sk_t = torch.as_tensor(cs_dated["cs_item_sk"].to_cupy(), dtype=torch.int64)
    cs_sold_date_days_t = torch.as_tensor(
        cs_dated["cs_sold_date_sk"].astype("int64").to_cupy(), dtype=torch.int64
    )
    cs_ext_discount_t = torch.as_tensor(
        cs_dated["cs_ext_discount_amt"].to_cupy(), dtype=torch.float64
    )

    # We've already filtered by date through the merge; pass-through bounds
    # so kernel mask doesn't drop anything (use min/max of cs_sold_date_sk).
    if cs_sold_date_days_t.numel() > 0:
        lo = int(cs_sold_date_days_t.min().item())
        hi = int(cs_sold_date_days_t.max().item())
    else:
        lo, hi = 0, 0

    i_item_sk_t = torch.as_tensor(df_item_f["i_item_sk"].to_cupy(), dtype=torch.int64)

    res = _query_core(
        cs_item_sk_t,
        cs_sold_date_days_t,
        cs_ext_discount_t,
        i_item_sk_t,
        lo,
        hi,
        threshold_mult,
    )
    return float(res.item())
