```python
import torch
import cudf
from typing import Tuple


def _query_core(
    ws_ext_sales_price: torch.Tensor,
    ws_quantity: torch.Tensor,
    ws_net_paid: torch.Tensor,
    ws_d_moy: torch.Tensor,
    ws_group_id: torch.Tensor,
    cs_sales_price: torch.Tensor,
    cs_quantity: torch.Tensor,
    cs_net_paid_inc_tax: torch.Tensor,
    cs_d_moy: torch.Tensor,
    cs_group_id: torch.Tensor,
    w_sq_ft: torch.Tensor,
    num_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ws_sales_amt = ws_ext_sales_price * ws_quantity.to(torch.float64)
    ws_net_amt = ws_net_paid * ws_quantity.to(torch.float64)
    cs_sales_amt = cs_sales_price * cs_quantity.to(torch.float64)
    cs_net_amt = cs_net_paid_inc_tax * cs_quantity.to(torch.float64)

    device = w_sq_ft.device
    sales_per_month = torch.zeros((12, num_groups), dtype=torch.float64, device=device)
    net_per_month = torch.zeros((12, num_groups), dtype=torch.float64, device=device)

    for m in range(1, 13):
        if ws_d_moy.numel() > 0:
            ws_mask = (ws_d_moy == m)
            if bool(ws_mask.any().item()):
                sales_per_month[m - 1].scatter_add_(0, ws_group_id[ws_mask], ws_sales_amt[ws_mask])
                net_per_month[m - 1].scatter_add_(0, ws_group_id[ws_mask], ws_net_amt[ws_mask])
        if cs_d_moy.numel() > 0:
            cs_mask = (cs_d_moy == m)
            if bool(cs_mask.any().item()):
                sales_per_month[m - 1].scatter_add_(0, cs_group_id[cs_mask], cs_sales_amt[cs_mask])
                net_per_month[m - 1].scatter_add_(0, cs_group_id[cs_mask], cs_net_amt[cs_mask])

    sqft_d = w_sq_ft.to(torch.float64)
    nan_t = torch.tensor(float("nan"), dtype=torch.float64, device=sqft_d.device)
    invalid = (sqft_d == 0) | torch.isnan(sqft_d)
    safe_sqft = torch.where(invalid, nan_t, sqft_d)
    sales_per_sqft = sales_per_month / safe_sqft.unsqueeze(0)

    return sales_per_month, sales_per_sqft, net_per_month


def _to_t(series: cudf.Series, dtype: torch.dtype, fill) -> torch.Tensor:
    s = series.fillna(fill)
    return torch.as_tensor(s.to_cupy(), dtype=dtype)


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_val: int = 2001,
    t_time_lo: int = 30838,
    t_time_hi: int = 30838 + 28800,
    carrier_a: str = "DHL",
    carrier_b: str = "BARIAN",
    ship_carriers_label: str = "DHL,BARIAN",
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q66 — warehouse monthly sales/net/per-sq-ft for web_sales UNION ALL catalog_sales.
    Description: Per-warehouse, per-year monthly sales/net aggregates and per-sq-ft variants
                 from both web and catalog sales channels, top-N ordered by warehouse name.
    Params:
      d_year_val (int): year filter for date_dim.
      t_time_lo (int), t_time_hi (int): time window bounds (inclusive).
      carrier_a, carrier_b (str): allowed ship_mode carriers.
      ship_carriers_label (str): literal output column value.
      top_n (int): limit count.
    """
    df_web = tables["web_sales"]
    df_cat = tables["catalog_sales"]
    df_warehouse = tables["warehouse"]
    df_date = tables["date_dim"]
    df_time = tables["time_dim"]
    df_ship = tables["ship_mode"]

    date_f = df_date[df_date["d_year"] == d_year_val][["d_date_sk", "d_year", "d_moy"]]
    time_f = df_time[(df_time["t_time"] >= t_time_lo) & (df_time["t_time"] <= t_time_hi)][["t_time_sk"]]
    ship_f = df_ship[df_ship["sm_carrier"].isin([carrier_a, carrier_b])][["sm_ship_mode_sk"]]

    wh_cols = ["w_warehouse_sk", "w_warehouse_name", "w_warehouse_sq_ft",
               "w_city", "w_county", "w_state", "w_country"]
    wh = df_warehouse[wh_cols]

    ws = df_web[["ws_warehouse_sk", "ws_sold_date_sk", "ws_sold_time_sk",
                 "ws_ship_mode_sk", "ws_ext_sales_price", "ws_quantity", "ws_net_paid"]]
    ws = ws.dropna(subset=["ws_warehouse_sk", "ws_sold_date_sk", "ws_sold_time_sk", "ws_ship_mode_sk"])
    ws = ws.merge(date_f, left_on="ws_sold_date_sk", right_on="d_date_sk")
    ws = ws.merge(time_f, left_on="ws_sold_time_sk", right_on="t_time_sk")
    ws = ws.merge(ship_f, left_on="ws_ship_mode_sk", right_on="sm_ship_mode_sk")
    ws = ws.merge(wh[["w_warehouse_sk"]], left_on="ws_warehouse_sk", right_on="w_warehouse_sk")

    cs = df_cat[["cs_warehouse_sk", "cs_sold_date_sk", "cs_sold_time_sk",
                 "cs_ship_mode_sk", "cs_sales_price", "cs_quantity", "cs_net_paid_inc_tax"]]
    cs = cs.dropna(subset=["cs_warehouse_sk", "cs_sold_date_sk", "cs_sold_time_sk", "cs_ship_mode_sk"])
    cs = cs.merge(date_f, left_on="cs_sold_date_sk", right_on="d_date_sk")
    cs = cs.merge(time_f, left_on="cs_sold_time_sk", right_on="t_time_sk")
    cs = cs.merge(ship_f, left_on="cs_ship_mode_sk", right_on="sm_ship_mode_sk")
    cs = cs.merge(wh[["w_warehouse_sk"]], left_on="cs_warehouse_sk", right_on="w_warehouse_sk")

    groups = wh.drop_duplicates(subset=["w_warehouse_sk"]).reset_index(drop=True)
    groups["__gid"] = cudf.Series(range(len(groups)), dtype="int64")

    gid_map = groups[["w_warehouse_sk", "__gid"]]
    ws = ws.merge(gid_map, on="w_warehouse_sk")
    cs = cs.merge(gid_map, on="w_warehouse_sk")

    num_groups = len(groups)

    def _empty(dtype):
        return torch.zeros(0, dtype=dtype, device="cuda")

    if len(ws) > 0:
        ws_ext_sales_price_t = _to_t(ws["ws_ext_sales_price"], torch.float64, 0.0)
        ws_quantity_t = _to_t(ws["ws_quantity"], torch.int64, 0)
        ws_net_paid_t = _to_t(ws["ws_net_paid"], torch.float64, 0.0)
        ws_d_moy_t = _to_t(ws["d_moy"], torch.int64, 0)
        ws_gid_t = _to_t(ws["__gid"], torch.int64, 0)
    else:
        ws_ext_sales_price_t = _empty(torch.float64)
        ws_quantity_t = _empty(torch.int64)
        ws_net_paid_t = _empty(torch.float64)
        ws_d_moy_t = _empty(torch.int64)
        ws_gid_t = _empty(torch.int64)

    if len(cs) > 0:
        cs_sales_price_t = _to_t(cs["cs_sales_price"], torch.float64, 0.0)
        cs_quantity_t = _to_t(cs["cs_quantity"], torch.int64, 0)
        cs_net_paid_t = _to_t(cs["cs_net_paid_inc_tax"], torch.float64, 0.0)
        cs_d_moy_t = _to_t(cs["d_moy"], torch.int64, 0)
        cs_gid_t = _to_t(cs["__gid"], torch.int64, 0)
    else:
        cs_sales_price_t = _empty(torch.float64)
        cs_quantity_t = _empty(torch.int64)
        cs_net_paid_t = _empty(torch.float64)
        cs_d_moy_t = _empty(torch.int64)
        cs_gid_t = _empty(torch.int64)

    sqft_series = groups["w_warehouse_sq_ft"].astype("float64").fillna(float("nan"))
    w_sq_ft_t = torch.as_tensor(sqft_series.to_cupy(), dtype=torch.float64)

    sales_per_month, sales_per_sqft, net_per_month = _query_core(
        ws_ext_sales_price_t, ws_quantity_t, ws_net_paid_t, ws_d_moy_t, ws_gid_t,
        cs_sales_price_t, cs_quantity_t, cs_net_paid_t, cs_d_moy_t, cs_gid_t,
        w_sq_ft_t, num_groups,
    )

    n = num_groups
    months = ["jan", "feb", "mar", "apr", "may", "jun",
              "jul", "aug", "sep", "oct", "nov", "dec"]

    data = {
        "w_warehouse_name": groups["w_warehouse_name"].reset_index(drop=True),
        "w_warehouse_sq_ft": groups["w_warehouse_sq_ft"].reset_index(drop=True),
        "w_city": groups["w_city"].reset_index(drop=True),
        "w_county": groups["w_county"].reset_index(drop=True),
        "w_state": groups["w_state"].reset_index(drop=True),
        "w_country": groups["w_country"].reset_index(drop=True),
        "ship_carriers": cudf.Series([ship_carriers_label] * n, dtype="object"),
        "year_": cudf.Series([d_year_val] * n, dtype="int64"),
    }
    for i, mn in enumerate(months):
        data[f"{mn}_sales"] = sales_per_month[i]
    for i, mn in enumerate(months):
        data[f"{mn}_sales_per_sq_foot"] = sales_per_sqft[i]
    for i, mn in enumerate(months):
        data[f"{mn}_net"] = net_per_month[i]

    result = cudf.DataFrame(data)
    result = result.sort_values(by="w_warehouse_name", na_position="first").reset_index(drop=True)
    result = result.head(top_n)
