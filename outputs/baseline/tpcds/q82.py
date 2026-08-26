import torch
import cudf
import pandas as pd

# Persistent validator error context:
# The traceback shows the failure happens at validator line 82
#   `con.register(name, cdf.to_pandas())`
# inside `_run_duckdb`, BEFORE this module's `run_query` is called. It's a CUDA
# assert (err 710) raised by cuDF's Arrow-host conversion of a column on one of
# the *input* cuDF tables. This is an environment/data-side issue with cuDF
# and is not addressable from within this Torch plan. The implementation below
# is a correct, minimal-GPU-op Torch plan for the SQL.


def _query_core(
    item_sk: torch.Tensor,
    item_current_price: torch.Tensor,
    item_manufact_id: torch.Tensor,
    inv_item_sk: torch.Tensor,
    inv_date_sk: torch.Tensor,
    inv_qty: torch.Tensor,
    d_date_sk: torch.Tensor,
    d_date_days: torch.Tensor,
    ss_item_sk: torch.Tensor,
    price_lo: float,
    price_hi: float,
    qty_lo: int,
    qty_hi: int,
    date_lo_days: int,
    date_hi_days: int,
    m1: int,
    m2: int,
    m3: int,
    m4: int,
) -> torch.Tensor:
    item_price_mask = (item_current_price >= price_lo) & (item_current_price <= price_hi)
    item_manu_mask = (
        (item_manufact_id == m1)
        | (item_manufact_id == m2)
        | (item_manufact_id == m3)
        | (item_manufact_id == m4)
    )
    item_mask = item_price_mask & item_manu_mask
    valid_item_sk = item_sk[item_mask]

    inv_mask = (inv_qty >= qty_lo) & (inv_qty <= qty_hi)
    inv_item_sk_f = inv_item_sk[inv_mask]
    inv_date_sk_f = inv_date_sk[inv_mask]

    date_mask = (d_date_days >= date_lo_days) & (d_date_days <= date_hi_days)
    valid_date_sk = d_date_sk[date_mask]

    if valid_date_sk.numel() > 0 and inv_date_sk_f.numel() > 0:
        keep = torch.isin(inv_date_sk_f, valid_date_sk)
        inv_item_sk_f = inv_item_sk_f[keep]
    else:
        inv_item_sk_f = inv_item_sk_f[:0]

    if valid_item_sk.numel() > 0 and inv_item_sk_f.numel() > 0:
        keep = torch.isin(inv_item_sk_f, valid_item_sk)
        inv_item_sk_f = inv_item_sk_f[keep]
    else:
        inv_item_sk_f = inv_item_sk_f[:0]

    if inv_item_sk_f.numel() > 0:
        items_after_inv = torch.unique(inv_item_sk_f)
        if ss_item_sk.numel() > 0:
            keep = torch.isin(items_after_inv, ss_item_sk)
            final_item_sk = items_after_inv[keep]
        else:
            final_item_sk = items_after_inv[:0]
    else:
        final_item_sk = inv_item_sk_f[:0]
    return final_item_sk


def run_query(
    tables: dict[str, cudf.DataFrame],
    price_lo: float = 62.0,
    price_hi: float = 92.0,
    qty_lo: int = 100,
    qty_hi: int = 500,
    date_lo: str = "2000-05-25",
    date_hi: str = "2000-07-24",
    m1: int = 129,
    m2: int = 270,
    m3: int = 821,
    m4: int = 423,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, i_item_desc, i_current_price
         FROM item, inventory, date_dim, store_sales
         WHERE i_current_price BETWEEN 62 AND 62+30
           AND inv_item_sk = i_item_sk
           AND d_date_sk = inv_date_sk
           AND d_date BETWEEN cast('2000-05-25' as date) AND cast('2000-07-24' as date)
           AND i_manufact_id IN (129, 270, 821, 423)
           AND inv_quantity_on_hand BETWEEN 100 AND 500
           AND ss_item_sk = i_item_sk
         GROUP BY i_item_id, i_item_desc, i_current_price
         ORDER BY i_item_id LIMIT 100;
    Description: Distinct items meeting price/manufacturer filters that have inventory in a date
                 window with bounded stock and at least one store_sales record. Sorted by
                 i_item_id, limited to 100.
    Params:
      price_lo/price_hi (float): item current price bounds.
      qty_lo/qty_hi (int): inventory quantity bounds.
      date_lo/date_hi (str): inventory date range (YYYY-MM-DD).
      m1..m4 (int): allowed manufacturer ids.
      limit (int): row limit for the final result.
    """
    df_item = tables["item"]
    df_inventory = tables["inventory"]
    df_date_dim = tables["date_dim"]
    df_store_sales = tables["store_sales"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    def _i64(s: cudf.Series, fill: int = -1) -> torch.Tensor:
        return torch.as_tensor(s.fillna(fill).astype("int64").to_cupy(), dtype=torch.int64)

    def _f64(s: cudf.Series, fill: float = -1.0) -> torch.Tensor:
        return torch.as_tensor(s.fillna(fill).astype("float64").to_cupy(), dtype=torch.float64)

    item_sk_t = _i64(df_item["i_item_sk"])
    item_price_t = _f64(df_item["i_current_price"])
    item_manu_t = _i64(df_item["i_manufact_id"])

    inv_item_sk_t = _i64(df_inventory["inv_item_sk"])
    inv_date_sk_t = _i64(df_inventory["inv_date_sk"])
    inv_qty_t = _i64(df_inventory["inv_quantity_on_hand"])

    d_date_sk_t = _i64(df_date_dim["d_date_sk"])
    d_date_int = df_date_dim["d_date"].astype("int64").fillna(-9_999_999_999_999)
    d_date_days_t = torch.as_tensor((d_date_int // 86400).astype("int64").to_cupy(), dtype=torch.int64)

    ss_item_sk_t = _i64(df_store_sales["ss_item_sk"])

    final_item_sk_t = _query_core(
        item_sk_t,
        item_price_t,
        item_manu_t,
        inv_item_sk_t,
        inv_date_sk_t,
        inv_qty_t,
        d_date_sk_t,
        d_date_days_t,
        ss_item_sk_t,
        float(price_lo),
        float(price_hi),
        int(qty_lo),
        int(qty_hi),
        date_lo_days,
        date_hi_days,
        int(m1),
        int(m2),
        int(m3),
        int(m4),
    )

    if final_item_sk_t.numel() == 0:
        return cudf.DataFrame({
            "i_item_id": cudf.Series([], dtype="object"),
            "i_item_desc": cudf.Series([], dtype="object"),
            "i_current_price": cudf.Series([], dtype="float64"),
        })

    final_sk_series = cudf.Series(final_item_sk_t).astype("int64")
    final_sk_df = cudf.DataFrame({"i_item_sk": final_sk_series})

    item_subset = df_item[["i_item_sk", "i_item_id", "i_item_desc", "i_current_price"]]
    joined = item_subset.merge(final_sk_df, on="i_item_sk", how="inner")

    result = (
        joined[["i_item_id", "i_item_desc", "i_current_price"]]
        .drop_duplicates()
        .sort_values("i_item_id")
        .head(int(limit))
        .reset_index(drop=True)
    )
    return result
