import torch
import cudf
import pandas as pd


def _query_core(
    sel_orders: torch.Tensor,
    sel_cost: torch.Tensor,
    sel_profit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = sel_orders.device
    if sel_orders.numel() == 0:
        return (
            torch.tensor([0], dtype=torch.int64, device=device),
            torch.tensor([0.0], dtype=torch.float64, device=device),
            torch.tensor([0.0], dtype=torch.float64, device=device),
        )
    distinct_count = int(torch.unique(sel_orders).numel())
    total_cost = torch.sum(sel_cost).reshape(1).to(torch.float64)
    total_profit = torch.sum(sel_profit).reshape(1).to(torch.float64)
    return (
        torch.tensor([distinct_count], dtype=torch.int64, device=device),
        total_cost,
        total_profit,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1999-02-01",
    date_hi: str = "1999-04-02",
    state_val: str = "IL",
    company_val: str = "pri",
) -> cudf.DataFrame:
    """
    SQL: WITH ws_wh AS (SELECT ws1.ws_order_number, ws1.ws_warehouse_sk wh1, ws2.ws_warehouse_sk wh2
         FROM web_sales ws1, web_sales ws2 WHERE ws1.ws_order_number = ws2.ws_order_number
         AND ws1.ws_warehouse_sk <> ws2.ws_warehouse_sk)
         SELECT count(DISTINCT ws_order_number) AS "order count", sum(ws_ext_ship_cost) AS "total shipping cost",
         sum(ws_net_profit) AS "total net profit" FROM web_sales ws1, date_dim, customer_address, web_site
         WHERE d_date BETWEEN '1999-02-01' AND '1999-04-02' AND ws1.ws_ship_date_sk = d_date_sk
         AND ws1.ws_ship_addr_sk = ca_address_sk AND ca_state = 'IL' AND ws1.ws_web_site_sk = web_site_sk
         AND web_company_name = 'pri' AND ws1.ws_order_number IN (SELECT ws_order_number FROM ws_wh)
         AND ws1.ws_order_number IN (SELECT wr_order_number FROM web_returns, ws_wh
         WHERE wr_order_number = ws_wh.ws_order_number) ORDER BY count(DISTINCT ws_order_number) LIMIT 100;
    Description: TPC-DS Q95 - Web sales with multi-warehouse shipping joined with returns.
    Params:
      date_lo (str): start ship date.
      date_hi (str): end ship date.
      state_val (str): customer state filter.
      company_val (str): web company name filter.
    """
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]
    df_customer_address = tables["customer_address"]
    df_web_site = tables["web_site"]
    df_web_returns = tables["web_returns"]

    d_lo = pd.to_datetime(date_lo)
    d_hi = pd.to_datetime(date_hi)

    empty_result = cudf.DataFrame({
        "order count": cudf.Series([0], dtype="int64"),
        "total shipping cost": cudf.Series([0.0], dtype="float64"),
        "total net profit": cudf.Series([0.0], dtype="float64"),
    })

    # Filter dimension tables
    date_filtered = df_date_dim[
        (df_date_dim["d_date"] >= d_lo) & (df_date_dim["d_date"] <= d_hi)
    ][["d_date_sk"]].dropna()

    ca_filtered = df_customer_address[
        df_customer_address["ca_state"] == state_val
    ][["ca_address_sk"]].dropna()

    site_filtered = df_web_site[
        df_web_site["web_company_name"] == company_val
    ][["web_site_sk"]].dropna()

    if len(date_filtered) == 0 or len(ca_filtered) == 0 or len(site_filtered) == 0:
        return empty_result

    # ws_wh: orders with >=2 distinct warehouses
    ws_pairs = df_web_sales[["ws_order_number", "ws_warehouse_sk"]].dropna().drop_duplicates()
    if len(ws_pairs) == 0:
        return empty_result

    wh_counts = (
        ws_pairs.groupby("ws_order_number", as_index=False)
        .agg({"ws_warehouse_sk": "count"})
        .rename(columns={"ws_warehouse_sk": "wh_count"})
    )
    ws_wh_orders_df = wh_counts[wh_counts["wh_count"] > 1][["ws_order_number"]]
    if len(ws_wh_orders_df) == 0:
        return empty_result

    # web_returns intersected with ws_wh
    wr_unique = df_web_returns[["wr_order_number"]].dropna().drop_duplicates()
    wr_unique = wr_unique.rename(columns={"wr_order_number": "ws_order_number"})
    if len(wr_unique) == 0:
        return empty_result
    wr_orders_df = wr_unique.merge(ws_wh_orders_df, on="ws_order_number", how="inner")
    if len(wr_orders_df) == 0:
        return empty_result

    # Project ws1 needed columns and apply joins
    ws1 = df_web_sales[[
        "ws_order_number",
        "ws_ship_date_sk",
        "ws_ship_addr_sk",
        "ws_web_site_sk",
        "ws_ext_ship_cost",
        "ws_net_profit",
    ]].dropna(subset=["ws_order_number", "ws_ship_date_sk", "ws_ship_addr_sk", "ws_web_site_sk"])

    ws1 = ws1.merge(date_filtered, left_on="ws_ship_date_sk", right_on="d_date_sk", how="inner")
    if len(ws1) == 0:
        return empty_result

    ws1 = ws1.merge(ca_filtered, left_on="ws_ship_addr_sk", right_on="ca_address_sk", how="inner")
    if len(ws1) == 0:
        return empty_result

    ws1 = ws1.merge(site_filtered, left_on="ws_web_site_sk", right_on="web_site_sk", how="inner")
    if len(ws1) == 0:
        return empty_result

    ws1 = ws1.merge(ws_wh_orders_df.drop_duplicates(), on="ws_order_number", how="inner")
    if len(ws1) == 0:
        return empty_result

    ws1 = ws1.merge(wr_orders_df.drop_duplicates(), on="ws_order_number", how="inner")
    if len(ws1) == 0:
        return empty_result

    sel_orders_t = torch.as_tensor(
        ws1["ws_order_number"].astype("int64").to_cupy(), dtype=torch.int64
    )
    sel_cost_t = torch.as_tensor(
        ws1["ws_ext_ship_cost"].fillna(0).astype("float64").to_cupy(), dtype=torch.float64
    )
    sel_profit_t = torch.as_tensor(
        ws1["ws_net_profit"].fillna(0).astype("float64").to_cupy(), dtype=torch.float64
    )

    cnt_t, cost_t, profit_t = _query_core(sel_orders_t, sel_cost_t, sel_profit_t)

    cnt_val = int(cnt_t.item())
    cost_val = float(cost_t.item())
    profit_val = float(profit_t.item())

    return cudf.DataFrame({
        "order count": cudf.Series([cnt_val], dtype="int64"),
        "total shipping cost": cudf.Series([cost_val], dtype="float64"),
        "total net profit": cudf.Series([profit_val], dtype="float64"),
    })
