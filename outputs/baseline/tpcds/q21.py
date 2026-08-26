import torch
import cudf
import pandas as pd


def _query_core(
    d_date_days: torch.Tensor,
    inv_qty: torch.Tensor,
    split_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    qty_f = inv_qty.to(torch.float64)
    zeros = torch.zeros_like(qty_f)
    before_vals = torch.where(d_date_days < split_day, qty_f, zeros)
    after_vals = torch.where(d_date_days >= split_day, qty_f, zeros)
    return before_vals, after_vals


def run_query(
    tables: dict[str, cudf.DataFrame],
    price_lo: float = 0.99,
    price_hi: float = 1.49,
    date_lo: str = "2000-02-10",
    date_hi: str = "2000-04-10",
    split_date: str = "2000-03-11",
    ratio_lo: float = 2.0 / 3.0,
    ratio_hi: float = 3.0 / 2.0,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT * FROM (SELECT w_warehouse_name, i_item_id,
            sum(CASE WHEN d_date < '2000-03-11' THEN inv_quantity_on_hand ELSE 0 END) AS inv_before,
            sum(CASE WHEN d_date >= '2000-03-11' THEN inv_quantity_on_hand ELSE 0 END) AS inv_after
         FROM inventory, warehouse, item, date_dim
         WHERE i_current_price BETWEEN 0.99 AND 1.49
           AND i_item_sk = inv_item_sk AND inv_warehouse_sk = w_warehouse_sk AND inv_date_sk = d_date_sk
           AND d_date BETWEEN '2000-02-10' AND '2000-04-10'
         GROUP BY w_warehouse_name, i_item_id) x
         WHERE (CASE WHEN inv_before>0 THEN inv_after*1.0/inv_before ELSE NULL END) BETWEEN 2/3 AND 3/2
         ORDER BY w_warehouse_name NULLS FIRST, i_item_id NULLS FIRST LIMIT 100;
    Description: TPC-DS Q21 - Compares inventory before/after a pivot date per (warehouse, item).
    Params:
        price_lo, price_hi (float): item current price range.
        date_lo, date_hi (str): date_dim filter range.
        split_date (str): pivot date separating before/after.
        ratio_lo, ratio_hi (float): bounds on the inv_after/inv_before ratio.
        top_n (int): result row cap.
    """
    df_inventory = tables["inventory"]
    df_warehouse = tables["warehouse"]
    df_item = tables["item"]
    df_date_dim = tables["date_dim"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)
    split_day = int(pd.to_datetime(split_date).timestamp() // 86400)

    # Filter date_dim
    dd = df_date_dim[["d_date_sk", "d_date"]].copy()
    dd["d_date_days"] = (dd["d_date"].astype("int64") // 86400).astype("int32")
    dd = dd[(dd["d_date_days"] >= date_lo_days) & (dd["d_date_days"] <= date_hi_days)]
    dd = dd[["d_date_sk", "d_date_days"]]

    # Filter item
    it = df_item[
        (df_item["i_current_price"] >= price_lo)
        & (df_item["i_current_price"] <= price_hi)
    ][["i_item_sk", "i_item_id"]]

    wh = df_warehouse[["w_warehouse_sk", "w_warehouse_name"]]

    inv = df_inventory[
        ["inv_item_sk", "inv_warehouse_sk", "inv_date_sk", "inv_quantity_on_hand"]
    ]

    j1 = inv.merge(dd, left_on="inv_date_sk", right_on="d_date_sk")
    j2 = j1.merge(it, left_on="inv_item_sk", right_on="i_item_sk")
    j3 = j2.merge(wh, left_on="inv_warehouse_sk", right_on="w_warehouse_sk")

    # Compute before/after columns via Torch core
    before_t, after_t = _query_core(
        torch.as_tensor(j3["d_date_days"].astype("int32").to_cupy(), dtype=torch.int32),
        torch.as_tensor(j3["inv_quantity_on_hand"].to_cupy(), dtype=torch.float64),
        split_day,
    )

    # Build a small DF for groupby in cuDF (preserves NULLs in keys correctly)
    grp_df = cudf.DataFrame({
        "w_warehouse_name": j3["w_warehouse_name"].reset_index(drop=True),
        "i_item_id": j3["i_item_id"].reset_index(drop=True),
        "inv_before": cudf.Series(before_t),
        "inv_after": cudf.Series(after_t),
    })

    agg = grp_df.groupby(["w_warehouse_name", "i_item_id"], dropna=False, as_index=False).agg(
        {"inv_before": "sum", "inv_after": "sum"}
    )

    # Apply ratio filter
    inv_before = agg["inv_before"]
    inv_after = agg["inv_after"]
    valid = inv_before > 0
    ratio = inv_after / inv_before.where(valid, 1.0)  # avoid div-by-zero
    keep = valid & (ratio >= ratio_lo) & (ratio <= ratio_hi)
    agg = agg[keep].reset_index(drop=True)

    res = agg.sort_values(
        ["w_warehouse_name", "i_item_id"], na_position="first"
    ).head(top_n).reset_index(drop=True)

    return res[["w_warehouse_name", "i_item_id", "inv_before", "inv_after"]]
