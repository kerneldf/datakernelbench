import torch
import cudf
import pandas as pd


def _query_core(
    ws_order_number: torch.Tensor,
    ws_ext_ship_cost: torch.Tensor,
    ws_net_profit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if ws_order_number.numel() == 0:
        return (
            torch.tensor(0, dtype=torch.int64),
            torch.tensor(0.0, dtype=torch.float64),
            torch.tensor(0.0, dtype=torch.float64),
        )
    unique_orders = torch.unique(ws_order_number)
    order_count = torch.tensor(unique_orders.numel(), dtype=torch.int64)
    total_ship_cost = torch.sum(ws_ext_ship_cost)
    total_net_profit = torch.sum(ws_net_profit)
    return order_count, total_ship_cost, total_net_profit


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1999-02-01",
    date_hi: str = "1999-04-02",
    state_val: str = "IL",
    company_name: str = "pri",
) -> cudf.DataFrame:
    """
    SQL: SELECT count(DISTINCT ws_order_number) AS "order count", sum(ws_ext_ship_cost) AS "total shipping cost", sum(ws_net_profit) AS "total net profit" FROM web_sales ws1, date_dim, customer_address, web_site WHERE d_date BETWEEN '1999-02-01' AND cast('1999-04-02' AS date) AND ws1.ws_ship_date_sk = d_date_sk AND ws1.ws_ship_addr_sk = ca_address_sk AND ca_state = 'IL' AND ws1.ws_web_site_sk = web_site_sk AND web_company_name = 'pri' AND EXISTS (SELECT * FROM web_sales ws2 WHERE ws1.ws_order_number = ws2.ws_order_number AND ws1.ws_warehouse_sk <> ws2.ws_warehouse_sk) AND NOT EXISTS (SELECT * FROM web_returns wr1 WHERE ws1.ws_order_number = wr1.wr_order_number) ORDER BY count(DISTINCT ws_order_number) LIMIT 100;
    Description: TPC-DS Q94. Distinct order count, total ship cost, total net profit for web sales shipped in date range to a given state via a given web site company, where order has multiple warehouses and no returns.
    Params:
      date_lo (str): start ship date.
      date_hi (str): end ship date.
      state_val (str): customer address state filter.
      company_name (str): web site company name filter.
    """
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]
    df_customer_address = tables["customer_address"]
    df_web_site = tables["web_site"]
    df_web_returns = tables["web_returns"]

    # Date filter on date_dim
    date_lo_ts = cudf.Scalar(pd.to_datetime(date_lo), dtype="datetime64[s]")
    date_hi_ts = cudf.Scalar(pd.to_datetime(date_hi), dtype="datetime64[s]")
    dd_mask = (df_date_dim["d_date"] >= date_lo_ts) & (df_date_dim["d_date"] <= date_hi_ts)
    valid_date_sk = df_date_dim.loc[dd_mask, "d_date_sk"].dropna().astype("int64").reset_index(drop=True)

    # Customer address filter
    ca_mask = df_customer_address["ca_state"] == state_val
    valid_addr_sk = df_customer_address.loc[ca_mask, "ca_address_sk"].dropna().astype("int64").reset_index(drop=True)

    # Web site filter
    ws_mask = df_web_site["web_company_name"] == company_name
    valid_site_sk = df_web_site.loc[ws_mask, "web_site_sk"].dropna().astype("int64").reset_index(drop=True)

    # Web sales: select cols and drop nulls in keys
    ws1 = df_web_sales[
        [
            "ws_ship_date_sk",
            "ws_ship_addr_sk",
            "ws_web_site_sk",
            "ws_order_number",
            "ws_warehouse_sk",
            "ws_ext_ship_cost",
            "ws_net_profit",
        ]
    ].dropna(
        subset=[
            "ws_ship_date_sk",
            "ws_ship_addr_sk",
            "ws_web_site_sk",
            "ws_order_number",
            "ws_warehouse_sk",
        ]
    ).reset_index(drop=True)

    m = (
        ws1["ws_ship_date_sk"].astype("int64").isin(valid_date_sk)
        & ws1["ws_ship_addr_sk"].astype("int64").isin(valid_addr_sk)
        & ws1["ws_web_site_sk"].astype("int64").isin(valid_site_sk)
    )
    j3 = ws1.loc[m].reset_index(drop=True)

    # EXISTS: orders with >1 distinct warehouse_sk
    ws2 = df_web_sales[["ws_order_number", "ws_warehouse_sk"]].dropna().reset_index(drop=True)
    ws2["ws_order_number"] = ws2["ws_order_number"].astype("int64")
    ws2["ws_warehouse_sk"] = ws2["ws_warehouse_sk"].astype("int64")
    order_warehouse = ws2.drop_duplicates(subset=["ws_order_number", "ws_warehouse_sk"])
    wh_counts = order_warehouse.groupby("ws_order_number").size().reset_index(name="wh_count")
    multi_wh_set = wh_counts.loc[wh_counts["wh_count"] > 1, "ws_order_number"].astype("int64").reset_index(drop=True)

    # NOT EXISTS in web_returns
    returned = df_web_returns[["wr_order_number"]].dropna().drop_duplicates().reset_index(drop=True)
    returned_set = returned["wr_order_number"].astype("int64").reset_index(drop=True)

    if len(j3) == 0:
        order_count, ship_cost, net_profit = 0, 0.0, 0.0
    else:
        on = j3["ws_order_number"].astype("int64")
        exists_mask = on.isin(multi_wh_set)
        if len(returned_set) > 0:
            not_returned_mask = ~on.isin(returned_set)
        else:
            not_returned_mask = cudf.Series([True] * len(j3))
        final_mask = exists_mask & not_returned_mask
        j5 = j3.loc[final_mask].reset_index(drop=True)

        if len(j5) == 0:
            order_count, ship_cost, net_profit = 0, 0.0, 0.0
        else:
            order_count_t, ship_cost_t, net_profit_t = _query_core(
                torch.as_tensor(j5["ws_order_number"].astype("int64").to_cupy(), dtype=torch.int64),
                torch.as_tensor(j5["ws_ext_ship_cost"].astype("float64").to_cupy(), dtype=torch.float64),
                torch.as_tensor(j5["ws_net_profit"].astype("float64").to_cupy(), dtype=torch.float64),
            )
            order_count = int(order_count_t.item())
            ship_cost = float(ship_cost_t.item())
            net_profit = float(net_profit_t.item())

    return cudf.DataFrame({
        "order count": cudf.Series([order_count], dtype="int64"),
        "total shipping cost": cudf.Series([ship_cost], dtype="float64"),
        "total net profit": cudf.Series([net_profit], dtype="float64"),
    })
