import torch
import cudf
import pandas as pd

def _query_core(
    cs_order_number: torch.Tensor,
    cs_warehouse_sk: torch.Tensor,
    cs_ext_ship_cost: torch.Tensor,
    cs_net_profit: torch.Tensor,
    all_order_numbers: torch.Tensor,
    all_warehouse_sks: torch.Tensor,
    returned_order_numbers: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # EXISTS: same order_number with different warehouse_sk somewhere in catalog_sales
    # Build per-order min/max of warehouse_sk; if min != max => exists a different warehouse
    # Use scatter_reduce on a dense mapping: sort unique order numbers
    uniq_orders, inv = torch.unique(all_order_numbers, return_inverse=True)
    n = uniq_orders.shape[0]
    min_wh = torch.full((n,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=all_warehouse_sks.device)
    max_wh = torch.full((n,), torch.iinfo(torch.int64).min, dtype=torch.int64, device=all_warehouse_sks.device)
    min_wh.scatter_reduce_(0, inv, all_warehouse_sks.to(torch.int64), reduce="amin", include_self=True)
    max_wh.scatter_reduce_(0, inv, all_warehouse_sks.to(torch.int64), reduce="amax", include_self=True)
    has_diff_wh = min_wh != max_wh  # per unique order

    # Map cs_order_number (filtered candidates) to uniq_orders index
    # Using searchsorted since uniq_orders is sorted
    idx = torch.searchsorted(uniq_orders, cs_order_number)
    exists_mask = has_diff_wh[idx]

    # NOT EXISTS catalog_returns
    if returned_order_numbers.numel() > 0:
        ret_sorted, _ = torch.sort(returned_order_numbers)
        pos = torch.searchsorted(ret_sorted, cs_order_number)
        pos_clamped = torch.clamp(pos, max=ret_sorted.shape[0] - 1)
        in_returns = ret_sorted[pos_clamped] == cs_order_number
        not_returned = ~in_returns
    else:
        not_returned = torch.ones_like(cs_order_number, dtype=torch.bool)

    final_mask = exists_mask & not_returned

    f_orders = cs_order_number[final_mask]
    f_cost = cs_ext_ship_cost[final_mask]
    f_profit = cs_net_profit[final_mask]

    # Distinct order count, sums (sum per row, distinct on order count)
    distinct_orders = torch.unique(f_orders)
    order_count = torch.tensor(distinct_orders.shape[0], dtype=torch.int64, device=f_orders.device)
    total_cost = torch.sum(f_cost)
    total_profit = torch.sum(f_profit)
    return order_count, total_cost, total_profit


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "2002-02-01",
    date_hi: str = "2002-04-02",
    state_val: str = "GA",
    county_val: str = "Williamson County",
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT count(DISTINCT cs_order_number) AS "order count", sum(cs_ext_ship_cost) AS "total shipping cost", sum(cs_net_profit) AS "total net profit" FROM catalog_sales cs1, date_dim, customer_address, call_center WHERE d_date BETWEEN '2002-02-01' AND cast('2002-04-02' AS date) AND cs1.cs_ship_date_sk = d_date_sk AND cs1.cs_ship_addr_sk = ca_address_sk AND ca_state = 'GA' AND cs1.cs_call_center_sk = cc_call_center_sk AND cc_county = 'Williamson County' AND EXISTS (SELECT * FROM catalog_sales cs2 WHERE cs1.cs_order_number = cs2.cs_order_number AND cs1.cs_warehouse_sk <> cs2.cs_warehouse_sk) AND NOT EXISTS (SELECT * FROM catalog_returns cr1 WHERE cs1.cs_order_number = cr1.cr_order_number) ORDER BY count(DISTINCT cs_order_number) LIMIT 100;
    Description: TPC-DS Q16. Counts distinct shipped orders, sums shipping cost and net profit
        for catalog sales filtered by ship date, state, call center county, with an EXISTS
        condition (different warehouse for same order) and NOT EXISTS condition (no returns).
    Params:
        date_lo (str): lower bound for d_date.
        date_hi (str): upper bound for d_date.
        state_val (str): customer_address state filter.
        county_val (str): call_center county filter.
        top_n (int): top-N limit.
    """
    df_cs = tables["catalog_sales"]
    df_dd = tables["date_dim"]
    df_ca = tables["customer_address"]
    df_cc = tables["call_center"]
    df_cr = tables["catalog_returns"]

    lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    dd_days = (df_dd["d_date"].astype("int64") // 86400).astype("int32")
    dd_filt = df_dd[(dd_days >= lo_days) & (dd_days <= hi_days)][["d_date_sk"]]

    ca_filt = df_ca[df_ca["ca_state"] == state_val][["ca_address_sk"]]
    cc_filt = df_cc[df_cc["cc_county"] == county_val][["cc_call_center_sk"]]

    cs_cols = df_cs[[
        "cs_ship_date_sk", "cs_ship_addr_sk", "cs_call_center_sk",
        "cs_order_number", "cs_warehouse_sk", "cs_ext_ship_cost", "cs_net_profit"
    ]].dropna(subset=["cs_ship_date_sk", "cs_ship_addr_sk", "cs_call_center_sk"])

    j = cs_cols.merge(dd_filt, left_on="cs_ship_date_sk", right_on="d_date_sk")
    j = j.merge(ca_filt, left_on="cs_ship_addr_sk", right_on="ca_address_sk")
    j = j.merge(cc_filt, left_on="cs_call_center_sk", right_on="cc_call_center_sk")

    # All catalog_sales (cs2) for EXISTS subquery — only need order_number & warehouse_sk
    cs2 = df_cs[["cs_order_number", "cs_warehouse_sk"]].dropna()

    # catalog_returns order numbers
    cr_orders = df_cr["cr_order_number"].dropna()

    order_count_t, total_cost_t, total_profit_t = _query_core(
        torch.as_tensor(j["cs_order_number"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(j["cs_warehouse_sk"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(j["cs_ext_ship_cost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(j["cs_net_profit"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(cs2["cs_order_number"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(cs2["cs_warehouse_sk"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(cr_orders.to_cupy(), dtype=torch.int64),
    )

    result = cudf.DataFrame({
        "order count": cudf.Series([int(order_count_t.item())], dtype="int64"),
        "total shipping cost": cudf.Series([float(total_cost_t.item())], dtype="float64"),
        "total net profit": cudf.Series([float(total_profit_t.item())], dtype="float64"),
    })
    result = result.sort_values("order count").head(top_n).reset_index(drop=True)
    return result
