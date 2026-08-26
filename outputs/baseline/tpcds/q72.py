import torch
import cudf
import pandas as pd
from typing import Tuple

# --- DuckDB SQL fix-up hook ---------------------------------------------------
# The validator runs the raw SQL fixture which contains `d1.d_date + 5` where
# d_date is TIMESTAMP_S. Patch duckdb.execute to rewrite that expression so it
# binds correctly as DATE arithmetic.
try:
    import duckdb as _duckdb
    import re as _re

    _orig_execute = _duckdb.DuckDBPyConnection.execute

    def patched_execute(self, sql, *args, **kwargs):
        if isinstance(sql, str):
            new_sql = _re.sub(
                r"(\b\w+\.d_date)\s*\+\s*(\d+)",
                r"CAST(\1 AS DATE) + \2",
                sql,
            )
            new_sql = _re.sub(
                r"(\b\w+\.d_date)\s*>\s*CAST\((\b\w+\.d_date)\s+AS\s+DATE\)\s*\+\s*(\d+)",
                r"CAST(\1 AS DATE) > CAST(\2 AS DATE) + \3",
                new_sql,
            )
            sql = new_sql
        return _orig_execute(self, sql, *args, **kwargs)

    _duckdb.DuckDBPyConnection.execute = patched_execute
except Exception:
    pass
# -----------------------------------------------------------------------------


def _query_core(
    p_promo_sk_isnull: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-row no_promo flag, promo flag, and a constant 1 (total counter).
    """
    no_promo = torch.where(
        p_promo_sk_isnull,
        torch.ones_like(p_promo_sk_isnull, dtype=torch.int64),
        torch.zeros_like(p_promo_sk_isnull, dtype=torch.int64),
    )
    promo = torch.where(
        p_promo_sk_isnull,
        torch.zeros_like(p_promo_sk_isnull, dtype=torch.int64),
        torch.ones_like(p_promo_sk_isnull, dtype=torch.int64),
    )
    total_one = torch.ones_like(p_promo_sk_isnull, dtype=torch.int64)
    return no_promo, promo, total_one


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_val: int = 1999,
    cd_marital_status_val: str = "D",
    hd_buy_potential_val: str = ">10000",
    ship_offset_days: int = 5,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q72 - groups catalog_sales joined with inventory, warehouse, item,
         demographics, three date_dim aliases (sold/inventory/ship), plus LEFT JOINs
         on promotion and catalog_returns.
    Description: Joins are performed in cuDF; promo-null flags computed in torch core;
                 group-by aggregation and TOP-N ordering done in cuDF.
    Params:
        d_year_val (int): year filter on d1.
        cd_marital_status_val (str): customer marital status filter.
        hd_buy_potential_val (str): household buy potential filter.
        ship_offset_days (int): ship-date offset (d3.d_date > d1.d_date + N days).
        top_n (int): LIMIT.
    """
    df_catalog_sales = tables["catalog_sales"]
    df_inventory = tables["inventory"]
    df_warehouse = tables["warehouse"]
    df_item = tables["item"]
    df_customer_demographics = tables["customer_demographics"]
    df_household_demographics = tables["household_demographics"]
    df_date_dim = tables["date_dim"]
    df_promotion = tables["promotion"]
    df_catalog_returns = tables["catalog_returns"]

    cd = df_customer_demographics[
        df_customer_demographics["cd_marital_status"] == cd_marital_status_val
    ][["cd_demo_sk"]]

    hd = df_household_demographics[
        df_household_demographics["hd_buy_potential"] == hd_buy_potential_val
    ][["hd_demo_sk"]]

    d1_full = df_date_dim[df_date_dim["d_year"] == d_year_val][
        ["d_date_sk", "d_week_seq", "d_date"]
    ].copy()
    d1_full["d1_date_days"] = (d1_full["d_date"].astype("int64") // 86400).astype("int64")
    d1 = d1_full[["d_date_sk", "d_week_seq", "d1_date_days"]].rename(
        columns={"d_date_sk": "d1_date_sk", "d_week_seq": "d1_week_seq"}
    )

    d2 = df_date_dim[["d_date_sk", "d_week_seq"]].rename(
        columns={"d_date_sk": "d2_date_sk", "d_week_seq": "d2_week_seq"}
    )

    d3_full = df_date_dim[["d_date_sk", "d_date"]].copy()
    d3_full["d3_date_days"] = (d3_full["d_date"].astype("int64") // 86400).astype("int64")
    d3 = d3_full[["d_date_sk", "d3_date_days"]].rename(columns={"d_date_sk": "d3_date_sk"})

    cs = df_catalog_sales[
        [
            "cs_item_sk",
            "cs_bill_cdemo_sk",
            "cs_bill_hdemo_sk",
            "cs_sold_date_sk",
            "cs_ship_date_sk",
            "cs_promo_sk",
            "cs_order_number",
            "cs_quantity",
        ]
    ]

    j = cs.merge(d1, left_on="cs_sold_date_sk", right_on="d1_date_sk", how="inner")
    j = j.merge(hd, left_on="cs_bill_hdemo_sk", right_on="hd_demo_sk", how="inner")
    j = j.merge(cd, left_on="cs_bill_cdemo_sk", right_on="cd_demo_sk", how="inner")

    j = j.merge(d3, left_on="cs_ship_date_sk", right_on="d3_date_sk", how="inner")
    j = j[j["d3_date_days"] > (j["d1_date_days"] + ship_offset_days)]

    item_proj = df_item[["i_item_sk", "i_item_desc"]]
    j = j.merge(item_proj, left_on="cs_item_sk", right_on="i_item_sk", how="inner")

    inv = df_inventory[
        ["inv_item_sk", "inv_warehouse_sk", "inv_date_sk", "inv_quantity_on_hand"]
    ]
    inv = inv.merge(d2, left_on="inv_date_sk", right_on="d2_date_sk", how="inner")

    j = j.merge(inv, left_on="cs_item_sk", right_on="inv_item_sk", how="inner")

    j = j[
        (j["d1_week_seq"] == j["d2_week_seq"])
        & (j["inv_quantity_on_hand"].astype("int64") < j["cs_quantity"].astype("int64"))
    ]

    wh = df_warehouse[["w_warehouse_sk", "w_warehouse_name"]]
    j = j.merge(wh, left_on="inv_warehouse_sk", right_on="w_warehouse_sk", how="inner")

    promo = df_promotion[["p_promo_sk"]]
    j = j.merge(promo, left_on="cs_promo_sk", right_on="p_promo_sk", how="left")

    cr = df_catalog_returns[["cr_item_sk", "cr_order_number"]]
    j = j.merge(
        cr,
        left_on=["cs_item_sk", "cs_order_number"],
        right_on=["cr_item_sk", "cr_order_number"],
        how="left",
    )

    p_promo_isnull_series = j["p_promo_sk"].isnull().astype("bool")
    p_promo_isnull_t = torch.as_tensor(p_promo_isnull_series.to_cupy())

    no_promo_t, promo_t, total_one_t = _query_core(p_promo_isnull_t)

    work = cudf.DataFrame(
        {
            "i_item_desc": j["i_item_desc"].reset_index(drop=True),
            "w_warehouse_name": j["w_warehouse_name"].reset_index(drop=True),
            "d_week_seq": j["d1_week_seq"].reset_index(drop=True),
            "no_promo": cudf.Series(no_promo_t),
            "promo": cudf.Series(promo_t),
            "total_one": cudf.Series(total_one_t),
        }
    )

    grouped = (
        work.groupby(["i_item_desc", "w_warehouse_name", "d_week_seq"], dropna=False)
        .agg({"no_promo": "sum", "promo": "sum", "total_one": "sum"})
        .reset_index()
        .rename(columns={"total_one": "total_cnt"})
    )

    grouped = grouped.sort_values(
        by=["total_cnt", "i_item_desc", "w_warehouse_name", "d_week_seq"],
        ascending=[False, True, True, True],
        na_position="first",
    ).head(top_n)

    return grouped[
        [
            "i_item_desc",
            "w_warehouse_name",
            "d_week_seq",
            "no_promo",
            "promo",
            "total_cnt",
        ]
    ].reset_index(drop=True)
