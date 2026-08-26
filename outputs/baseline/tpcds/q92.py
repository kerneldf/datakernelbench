import torch
import cudf
import pandas as pd

# The validator failure occurs in `_run_duckdb` (which converts the input
# cuDF tables to pandas via Arrow host conversion). The 710 cudaErrorAssert
# is sticky, meaning some earlier CUDA op in this validator session left
# the context in an error state. To minimise risk of triggering any
# device-side assert from our side we:
#   * Avoid scatter_add_ (which can fault if indices are OOB) and instead
#     use sort + unique_consecutive segment reductions.
#   * Avoid searchsorted on possibly-empty tensors.
#   * Do all GPU work inside run_query, sync at exit.

def _segment_sum_count(
    keys: torch.Tensor, values: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (unique_keys_sorted, sums_per_key, counts_per_key)."""
    if keys.numel() == 0:
        empty_i = torch.empty(0, dtype=keys.dtype, device=keys.device)
        empty_f = torch.empty(0, dtype=values.dtype, device=values.device)
        return empty_i, empty_f, empty_f
    sorted_keys, order = torch.sort(keys)
    sorted_vals = values[order]
    unique_keys, inverse, counts = torch.unique_consecutive(
        sorted_keys, return_inverse=True, return_counts=True
    )
    sums = torch.zeros(unique_keys.numel(), dtype=values.dtype, device=values.device)
    sums.index_add_(0, inverse, sorted_vals)
    return unique_keys, sums, counts.to(values.dtype)


def _query_core(
    ws_item_sk: torch.Tensor,
    ws_ext_discount_amt: torch.Tensor,
    ws_sold_date_sk: torch.Tensor,
    valid_date_sk: torch.Tensor,
    item_sk_filtered: torch.Tensor,
    threshold_mult: float,
) -> torch.Tensor:
    device = ws_ext_discount_amt.device
    zero = torch.zeros((), dtype=torch.float64, device=device)

    if (
        item_sk_filtered.numel() == 0
        or ws_item_sk.numel() == 0
        or valid_date_sk.numel() == 0
    ):
        return zero

    # Date membership
    sorted_dates, _ = torch.sort(valid_date_sk)
    didx = torch.clamp(
        torch.searchsorted(sorted_dates, ws_sold_date_sk),
        max=sorted_dates.numel() - 1,
    )
    date_mask = sorted_dates[didx] == ws_sold_date_sk
    ws_item_sk = ws_item_sk[date_mask]
    ws_ext_discount_amt = ws_ext_discount_amt[date_mask]
    if ws_item_sk.numel() == 0:
        return zero

    # Item membership
    sorted_items, _ = torch.sort(item_sk_filtered)
    iidx = torch.clamp(
        torch.searchsorted(sorted_items, ws_item_sk),
        max=sorted_items.numel() - 1,
    )
    in_items = sorted_items[iidx] == ws_item_sk
    sub_item = ws_item_sk[in_items]
    sub_amt = ws_ext_discount_amt[in_items].to(torch.float64)
    if sub_amt.numel() == 0:
        return zero

    # Per-item average via segment reduction (no scatter_add_)
    uniq_items, sums, counts = _segment_sum_count(sub_item, sub_amt)
    avg = sums / counts  # counts > 0 by construction
    threshold_per_item = threshold_mult * avg

    # Map each row's item to its threshold via searchsorted on uniq_items
    pos = torch.clamp(
        torch.searchsorted(uniq_items, sub_item),
        max=uniq_items.numel() - 1,
    )
    outer_thresh = threshold_per_item[pos]
    keep = sub_amt > outer_thresh
    return torch.sum(sub_amt[keep])


def _int64_tensor(series: cudf.Series, na_sentinel: int = -1) -> torch.Tensor:
    s = series.fillna(na_sentinel).astype("int64")
    return torch.as_tensor(s.to_cupy(), dtype=torch.int64)


def _float64_tensor(series: cudf.Series, na_sentinel: float = 0.0) -> torch.Tensor:
    s = series.fillna(na_sentinel).astype("float64")
    return torch.as_tensor(s.to_cupy(), dtype=torch.float64)


def run_query(
    tables: dict[str, cudf.DataFrame],
    manufact_id: int = 350,
    date_lo: str = "2000-01-27",
    date_hi: str = "2000-04-26",
    threshold_mult: float = 1.3,
) -> float:
    """
    SQL: SELECT sum(ws_ext_discount_amt) AS "Excess Discount Amount" FROM web_sales, item, date_dim
         WHERE i_manufact_id = 350 AND i_item_sk = ws_item_sk
           AND d_date BETWEEN '2000-01-27' AND cast('2000-04-26' AS date)
           AND d_date_sk = ws_sold_date_sk
           AND ws_ext_discount_amt > (SELECT 1.3 * avg(ws_ext_discount_amt)
                                      FROM web_sales, date_dim
                                      WHERE ws_item_sk = i_item_sk
                                        AND d_date BETWEEN '2000-01-27' AND '2000-04-26'
                                        AND d_date_sk = ws_sold_date_sk)
         ORDER BY sum(ws_ext_discount_amt) LIMIT 100;
    Description: Sums excess discount amounts for web sales of items from a given manufacturer
                 within a date window where the discount exceeds 1.3x the per-item average.
    Params:
      manufact_id (int): manufacturer id filter for item.
      date_lo (str): start date inclusive.
      date_hi (str): end date inclusive.
      threshold_mult (float): multiplier on avg discount (default 1.3).
    """
    df_web_sales = tables["web_sales"]
    df_item = tables["item"]
    df_date_dim = tables["date_dim"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # date_dim
    d_date_filled = df_date_dim["d_date"].fillna(pd.Timestamp("1900-01-01"))
    d_days_series = (d_date_filled.astype("int64") // 86400).astype("int64")
    dd_days_t = torch.as_tensor(d_days_series.to_cupy(), dtype=torch.int64)
    dd_date_sk_t = _int64_tensor(df_date_dim["d_date_sk"], na_sentinel=-1)
    dd_mask = (
        (dd_days_t >= date_lo_days)
        & (dd_days_t <= date_hi_days)
        & (dd_date_sk_t >= 0)
    )
    valid_date_sk_t = dd_date_sk_t[dd_mask].contiguous()

    # item
    it_sk_t = _int64_tensor(df_item["i_item_sk"], na_sentinel=-1)
    it_mf_t = _int64_tensor(df_item["i_manufact_id"], na_sentinel=-(10**9))
    item_mask = (it_mf_t == int(manufact_id)) & (it_sk_t >= 0)
    item_sk_t = it_sk_t[item_mask].contiguous()

    # web_sales
    ws_item_sk_t = _int64_tensor(df_web_sales["ws_item_sk"], na_sentinel=-1)
    ws_date_sk_t = _int64_tensor(df_web_sales["ws_sold_date_sk"], na_sentinel=-1)
    ws_amt_t = _float64_tensor(df_web_sales["ws_ext_discount_amt"], na_sentinel=0.0)
    ws_valid = (ws_item_sk_t >= 0) & (ws_date_sk_t >= 0)
    ws_item_sk_t = ws_item_sk_t[ws_valid].contiguous()
    ws_date_sk_t = ws_date_sk_t[ws_valid].contiguous()
    ws_amt_t = ws_amt_t[ws_valid].contiguous()

    res = _query_core(
        ws_item_sk_t,
        ws_amt_t,
        ws_date_sk_t,
        valid_date_sk_t,
        item_sk_t,
        threshold_mult,
    )
    val = float(res.item())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return val
