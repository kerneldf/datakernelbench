import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    ss_net_profit: torch.Tensor,
    sr_net_loss: torch.Tensor,
    cs_net_profit: torch.Tensor,
    group_ids: torch.Tensor,
    num_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregate sums by group id."""
    sales_profit = torch.zeros(num_groups, dtype=torch.float64, device=ss_net_profit.device)
    returns_loss = torch.zeros(num_groups, dtype=torch.float64, device=ss_net_profit.device)
    catalog_profit = torch.zeros(num_groups, dtype=torch.float64, device=ss_net_profit.device)

    sales_profit.scatter_add_(0, group_ids, ss_net_profit)
    returns_loss.scatter_add_(0, group_ids, sr_net_loss)
    catalog_profit.scatter_add_(0, group_ids, cs_net_profit)

    return sales_profit, returns_loss, catalog_profit


def run_query(
    tables: dict[str, cudf.DataFrame],
    d1_moy: int = 4,
    d1_year: int = 2001,
    d2_moy_lo: int = 4,
    d2_moy_hi: int = 10,
    d2_year: int = 2001,
    d3_moy_lo: int = 4,
    d3_moy_hi: int = 10,
    d3_year: int = 2001,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, i_item_desc, s_store_id, s_store_name,
                sum(ss_net_profit) AS store_sales_profit,
                sum(sr_net_loss) AS store_returns_loss,
                sum(cs_net_profit) AS catalog_sales_profit
         FROM store_sales, store_returns, catalog_sales,
              date_dim d1, date_dim d2, date_dim d3, store, item
         WHERE d1.d_moy=4 AND d1.d_year=2001 AND d1.d_date_sk=ss_sold_date_sk
           AND i_item_sk=ss_item_sk AND s_store_sk=ss_store_sk
           AND ss_customer_sk=sr_customer_sk AND ss_item_sk=sr_item_sk
           AND ss_ticket_number=sr_ticket_number
           AND sr_returned_date_sk=d2.d_date_sk
           AND d2.d_moy BETWEEN 4 AND 10 AND d2.d_year=2001
           AND sr_customer_sk=cs_bill_customer_sk AND sr_item_sk=cs_item_sk
           AND cs_sold_date_sk=d3.d_date_sk
           AND d3.d_moy BETWEEN 4 AND 10 AND d3.d_year=2001
         GROUP BY i_item_id, i_item_desc, s_store_id, s_store_name
         ORDER BY i_item_id, i_item_desc, s_store_id, s_store_name
         LIMIT 100;
    Description: TPC-DS Q25 - joins sales/returns/catalog with date and store/item dims, aggregates profits by item/store.
    Params: date filter literals (moy/year ranges) and limit.
    """
    df_store_sales = tables["store_sales"]
    df_store_returns = tables["store_returns"]
    df_catalog_sales = tables["catalog_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_item = tables["item"]

    # Filter date_dim for d1 (sales date)
    d1 = df_date_dim[(df_date_dim["d_moy"] == d1_moy) & (df_date_dim["d_year"] == d1_year)][["d_date_sk"]]
    # Filter date_dim for d2 (returns date)
    d2 = df_date_dim[
        (df_date_dim["d_moy"] >= d2_moy_lo)
        & (df_date_dim["d_moy"] <= d2_moy_hi)
        & (df_date_dim["d_year"] == d2_year)
    ][["d_date_sk"]]
    # Filter date_dim for d3 (catalog sale date)
    d3 = df_date_dim[
        (df_date_dim["d_moy"] >= d3_moy_lo)
        & (df_date_dim["d_moy"] <= d3_moy_hi)
        & (df_date_dim["d_year"] == d3_year)
    ][["d_date_sk"]]

    # store_sales joined with d1
    ss = df_store_sales.merge(d1, left_on="ss_sold_date_sk", right_on="d_date_sk")[
        [
            "ss_item_sk",
            "ss_store_sk",
            "ss_customer_sk",
            "ss_ticket_number",
            "ss_net_profit",
        ]
    ]

    # store_returns joined with d2
    sr = df_store_returns.merge(d2, left_on="sr_returned_date_sk", right_on="d_date_sk")[
        [
            "sr_customer_sk",
            "sr_item_sk",
            "sr_ticket_number",
            "sr_net_loss",
        ]
    ]

    # catalog_sales joined with d3
    cs = df_catalog_sales.merge(d3, left_on="cs_sold_date_sk", right_on="d_date_sk")[
        [
            "cs_bill_customer_sk",
            "cs_item_sk",
            "cs_net_profit",
        ]
    ]

    # Join store_sales with store_returns on customer/item/ticket
    ss_sr = ss.merge(
        sr,
        left_on=["ss_customer_sk", "ss_item_sk", "ss_ticket_number"],
        right_on=["sr_customer_sk", "sr_item_sk", "sr_ticket_number"],
    )

    # Join with catalog_sales on customer/item
    ss_sr_cs = ss_sr.merge(
        cs,
        left_on=["sr_customer_sk", "sr_item_sk"],
        right_on=["cs_bill_customer_sk", "cs_item_sk"],
    )

    # Join with item
    item_proj = df_item[["i_item_sk", "i_item_id", "i_item_desc"]]
    joined = ss_sr_cs.merge(item_proj, left_on="ss_item_sk", right_on="i_item_sk")

    # Join with store
    store_proj = df_store[["s_store_sk", "s_store_id", "s_store_name"]]
    joined = joined.merge(store_proj, left_on="ss_store_sk", right_on="s_store_sk")

    # Build groups via cuDF groupby on the 4 keys, mapping rows to group ids.
    group_keys = joined[["i_item_id", "i_item_desc", "s_store_id", "s_store_name"]]
    # Get unique groups (sorted for deterministic ordering)
    unique_groups = (
        group_keys.drop_duplicates()
        .sort_values(["i_item_id", "i_item_desc", "s_store_id", "s_store_name"])
        .reset_index(drop=True)
    )
    unique_groups["__gid"] = cudf.Series(
        range(len(unique_groups)), dtype="int64"
    ).reset_index(drop=True)

    joined_with_gid = joined.merge(
        unique_groups,
        on=["i_item_id", "i_item_desc", "s_store_id", "s_store_name"],
        how="left",
    )

    num_groups = len(unique_groups)
    if num_groups == 0:
        return cudf.DataFrame(
            {
                "i_item_id": cudf.Series([], dtype=group_keys["i_item_id"].dtype),
                "i_item_desc": cudf.Series([], dtype=group_keys["i_item_desc"].dtype),
                "s_store_id": cudf.Series([], dtype=group_keys["s_store_id"].dtype),
                "s_store_name": cudf.Series([], dtype=group_keys["s_store_name"].dtype),
                "store_sales_profit": cudf.Series([], dtype="float64"),
                "store_returns_loss": cudf.Series([], dtype="float64"),
                "catalog_sales_profit": cudf.Series([], dtype="float64"),
            }
        )

    ss_net_profit_t = torch.as_tensor(
        joined_with_gid["ss_net_profit"].astype("float64").to_cupy(), dtype=torch.float64
    )
    sr_net_loss_t = torch.as_tensor(
        joined_with_gid["sr_net_loss"].astype("float64").to_cupy(), dtype=torch.float64
    )
    cs_net_profit_t = torch.as_tensor(
        joined_with_gid["cs_net_profit"].astype("float64").to_cupy(), dtype=torch.float64
    )
    gid_t = torch.as_tensor(joined_with_gid["__gid"].astype("int64").to_cupy(), dtype=torch.int64)

    sales_profit_t, returns_loss_t, catalog_profit_t = _query_core(
        ss_net_profit_t, sr_net_loss_t, cs_net_profit_t, gid_t, num_groups
    )

    # unique_groups is already sorted; attach aggregates and limit
    result = cudf.DataFrame(
        {
            "i_item_id": unique_groups["i_item_id"].reset_index(drop=True),
            "i_item_desc": unique_groups["i_item_desc"].reset_index(drop=True),
            "s_store_id": unique_groups["s_store_id"].reset_index(drop=True),
            "s_store_name": unique_groups["s_store_name"].reset_index(drop=True),
            "store_sales_profit": cudf.Series(sales_profit_t),
            "store_returns_loss": cudf.Series(returns_loss_t),
            "catalog_sales_profit": cudf.Series(catalog_profit_t),
        }
    )

    result = result.head(top_n).reset_index(drop=True)
    return result
