import torch
import cudf
import pandas as pd

def _query_core(
    i_item_sk: torch.Tensor,
    i_current_price: torch.Tensor,
    i_manufact_id: torch.Tensor,
    inv_item_sk: torch.Tensor,
    inv_date_sk: torch.Tensor,
    inv_qty: torch.Tensor,
    price_lo: float,
    price_hi: float,
    m1: int,
    m2: int,
    m3: int,
    m4: int,
    qty_lo: int,
    qty_hi: int,
    date_sk_lo: int,
    date_sk_hi: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Filter item: price range and manufact_id IN (...)
    item_mask = (
        (i_current_price >= price_lo)
        & (i_current_price <= price_hi)
        & (
            (i_manufact_id == m1)
            | (i_manufact_id == m2)
            | (i_manufact_id == m3)
            | (i_manufact_id == m4)
        )
    )
    item_idx = torch.nonzero(item_mask, as_tuple=True)[0]
    item_keys = i_item_sk[item_idx]

    # Filter inventory: qty range and date_sk range (replaces date_dim join via filter)
    inv_mask = (
        (inv_qty >= qty_lo)
        & (inv_qty <= qty_hi)
        & (inv_date_sk >= date_sk_lo)
        & (inv_date_sk <= date_sk_hi)
    )
    inv_keys = inv_item_sk[inv_mask]

    # Items present in inventory matches (semi-join)
    in_inv = torch.isin(item_keys, inv_keys)
    final_item_idx = item_idx[in_inv]
    return final_item_idx, item_keys[in_inv]


def run_query(
    tables: dict[str, cudf.DataFrame],
    price_lo: float = 68.0,
    price_delta: float = 30.0,
    manufact_ids: tuple[int, int, int, int] = (677, 940, 694, 808),
    qty_lo: int = 100,
    qty_hi: int = 500,
    date_lo: str = "2000-02-01",
    date_hi: str = "2000-04-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, i_item_desc, i_current_price FROM item, inventory, date_dim, catalog_sales
         WHERE i_current_price BETWEEN 68 AND 68+30 AND inv_item_sk = i_item_sk
           AND d_date_sk = inv_date_sk
           AND d_date BETWEEN '2000-02-01' AND '2000-04-01'
           AND i_manufact_id IN (677, 940, 694, 808)
           AND inv_quantity_on_hand BETWEEN 100 AND 500
           AND cs_item_sk = i_item_sk
         GROUP BY i_item_id, i_item_desc, i_current_price
         ORDER BY i_item_id LIMIT 100;
    Description: Finds items in given price/manufact range that have inventory in date window
                 and exist in catalog_sales. Returns distinct (id, desc, price) ordered by id.
    Params:
      price_lo (float): lower price bound.
      price_delta (float): upper bound offset (price_lo + price_delta).
      manufact_ids (tuple): four manufact ids filter.
      qty_lo, qty_hi (int): inventory quantity range.
      date_lo, date_hi (str): inventory date range (via date_dim).
    """
    df_item = tables["item"]
    df_inventory = tables["inventory"]
    df_date_dim = tables["date_dim"]
    df_cs = tables["catalog_sales"]

    price_hi = price_lo + price_delta
    m1, m2, m3, m4 = manufact_ids

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    d_date_days = (df_date_dim["d_date"].astype("int64") // 86400).astype("int64")
    dd_mask = (d_date_days >= date_lo_days) & (d_date_days <= date_hi_days)
    valid_date_sk = df_date_dim["d_date_sk"][dd_mask]
    if len(valid_date_sk) > 0:
        date_sk_lo = int(valid_date_sk.min())
        date_sk_hi = int(valid_date_sk.max())
    else:
        date_sk_lo = 1
        date_sk_hi = 0  # empty range

    # Tensors
    i_item_sk_t = torch.as_tensor(df_item["i_item_sk"].to_cupy(), dtype=torch.int64)
    i_price_t = torch.as_tensor(df_item["i_current_price"].to_cupy(), dtype=torch.float64)
    i_manu_t = torch.as_tensor(df_item["i_manufact_id"].fillna(-1).to_cupy(), dtype=torch.int64)

    inv_item_sk_t = torch.as_tensor(df_inventory["inv_item_sk"].to_cupy(), dtype=torch.int64)
    inv_date_sk_t = torch.as_tensor(df_inventory["inv_date_sk"].to_cupy(), dtype=torch.int64)
    inv_qty_t = torch.as_tensor(df_inventory["inv_quantity_on_hand"].fillna(-1).to_cupy(), dtype=torch.int64)

    item_idx_t, _ = _query_core(
        i_item_sk_t,
        i_price_t,
        i_manu_t,
        inv_item_sk_t,
        inv_date_sk_t,
        inv_qty_t,
        float(price_lo),
        float(price_hi),
        int(m1), int(m2), int(m3), int(m4),
        int(qty_lo), int(qty_hi),
        date_sk_lo, date_sk_hi,
    )

    item_idx_cupy = item_idx_t.to(torch.int64)
    # Pull candidate item rows
    candidate_item_sk = df_item["i_item_sk"].iloc[item_idx_cupy].reset_index(drop=True)
    candidate_item_id = df_item["i_item_id"].iloc[item_idx_cupy].reset_index(drop=True)
    candidate_item_desc = df_item["i_item_desc"].iloc[item_idx_cupy].reset_index(drop=True)
    candidate_price = df_item["i_current_price"].iloc[item_idx_cupy].reset_index(drop=True)

    cand = cudf.DataFrame({
        "i_item_sk": candidate_item_sk,
        "i_item_id": candidate_item_id,
        "i_item_desc": candidate_item_desc,
        "i_current_price": candidate_price,
    })

    # Semi-join with catalog_sales on cs_item_sk = i_item_sk
    cs_keys = df_cs[["cs_item_sk"]].drop_duplicates()
    cand = cand.merge(cs_keys, left_on="i_item_sk", right_on="cs_item_sk", how="inner")

    # Group by id, desc, price
    grouped = (
        cand[["i_item_id", "i_item_desc", "i_current_price"]]
        .drop_duplicates()
        .sort_values("i_item_id")
        .head(100)
        .reset_index(drop=True)
    )

    return grouped
