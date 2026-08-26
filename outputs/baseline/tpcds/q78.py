import torch
import cudf
from typing import Tuple


def _query_core(ss_year: torch.Tensor, ss_item: torch.Tensor, ss_cust: torch.Tensor, ss_qty: torch.Tensor, ss_wc: torch.Tensor, ss_sp: torch.Tensor, ws_qty: torch.Tensor, ws_wc: torch.Tensor, ws_sp: torch.Tensor, cs_qty: torch.Tensor, cs_wc: torch.Tensor, cs_sp: torch.Tensor, target_year: int, top_n: int) -> Tuple[torch.Tensor, ...]:
    other_qty = ws_qty + cs_qty
    other_wc = ws_wc + cs_wc
    other_sp = ws_sp + cs_sp
    mask = (other_qty > 0) & (ss_year == target_year)
    ss_year_f = ss_year[mask]
    ss_item_f = ss_item[mask]
    ss_cust_f = ss_cust[mask]
    ss_qty_f = ss_qty[mask]
    ss_wc_f = ss_wc[mask]
    ss_sp_f = ss_sp[mask]
    other_qty_f = other_qty[mask]
    other_wc_f = other_wc[mask]
    other_sp_f = other_sp[mask]
    ratio_raw = (ss_qty_f.to(torch.float64) * 1.00) / other_qty_f.to(torch.float64)
    ratio = torch.round(ratio_raw * 100.0) / 100.0
    n = ss_year_f.shape[0]
    idx = torch.arange(n, device=ss_year_f.device)
    keys = [
        (ratio, False),
        (other_sp_f, False),
        (other_wc_f, False),
        (other_qty_f, False),
        (ss_sp_f, True),
        (ss_wc_f, True),
        (ss_qty_f, True),
        (ss_cust_f, False),
        (ss_item_f, False),
        (ss_year_f, False),
    ]
    for key, desc in keys:
        sorted_idx = torch.argsort(key[idx], descending=desc, stable=True)
        idx = idx[sorted_idx]
    idx = idx[:top_n]
    return (
        ss_year_f[idx], ss_item_f[idx], ss_cust_f[idx], ratio[idx],
        ss_qty_f[idx], ss_wc_f[idx], ss_sp_f[idx],
        other_qty_f[idx], other_wc_f[idx], other_sp_f[idx],
    )


def run_query(tables: dict[str, cudf.DataFrame], target_year: int = 2000, top_n: int = 100) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q78 - Compares store sales (without returns) to web/catalog sales (without returns) by year/item/customer with TOP 100.
    Description: Per (year,item,customer) computes store totals and other-channel (web+catalog) totals where no returns occurred, filters year=2000 with other_qty>0, sorted and limited.
    Params:
        target_year (int): year filter (default 2000).
        top_n (int): number of rows to return (default 100).
    """
    df_store_sales = tables["store_sales"]
    df_store_returns = tables["store_returns"]
    df_web_sales = tables["web_sales"]
    df_web_returns = tables["web_returns"]
    df_catalog_sales = tables["catalog_sales"]
    df_catalog_returns = tables["catalog_returns"]
    df_date_dim = tables["date_dim"]

    dd = df_date_dim[df_date_dim["d_year"] == target_year][["d_date_sk", "d_year"]]

    ss = df_store_sales[["ss_ticket_number", "ss_item_sk", "ss_sold_date_sk", "ss_customer_sk", "ss_quantity", "ss_wholesale_cost", "ss_sales_price"]]
    sr = df_store_returns[["sr_ticket_number", "sr_item_sk"]].copy()
    sr["_sr_marker"] = cudf.Series([1] * len(sr), dtype="int8")
    ss_j = ss.merge(sr, how="left", left_on=["ss_ticket_number", "ss_item_sk"], right_on=["sr_ticket_number", "sr_item_sk"])
    ss_j = ss_j[ss_j["_sr_marker"].isna()]
    ss_j = ss_j.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss_g = ss_j.groupby(["d_year", "ss_item_sk", "ss_customer_sk"], as_index=False).agg({"ss_quantity": "sum", "ss_wholesale_cost": "sum", "ss_sales_price": "sum"})
    ss_g = ss_g.rename(columns={"d_year": "ss_sold_year", "ss_quantity": "ss_qty", "ss_wholesale_cost": "ss_wc", "ss_sales_price": "ss_sp"})

    ws = df_web_sales[["ws_order_number", "ws_item_sk", "ws_sold_date_sk", "ws_bill_customer_sk", "ws_quantity", "ws_wholesale_cost", "ws_sales_price"]]
    wr = df_web_returns[["wr_order_number", "wr_item_sk"]].copy()
    wr["_wr_marker"] = cudf.Series([1] * len(wr), dtype="int8")
    ws_j = ws.merge(wr, how="left", left_on=["ws_order_number", "ws_item_sk"], right_on=["wr_order_number", "wr_item_sk"])
    ws_j = ws_j[ws_j["_wr_marker"].isna()]
    ws_j = ws_j.merge(dd, left_on="ws_sold_date_sk", right_on="d_date_sk")
    ws_g = ws_j.groupby(["d_year", "ws_item_sk", "ws_bill_customer_sk"], as_index=False).agg({"ws_quantity": "sum", "ws_wholesale_cost": "sum", "ws_sales_price": "sum"})
    ws_g = ws_g.rename(columns={"d_year": "ws_sold_year", "ws_bill_customer_sk": "ws_customer_sk", "ws_quantity": "ws_qty", "ws_wholesale_cost": "ws_wc", "ws_sales_price": "ws_sp"})

    cs = df_catalog_sales[["cs_order_number", "cs_item_sk", "cs_sold_date_sk", "cs_bill_customer_sk", "cs_quantity", "cs_wholesale_cost", "cs_sales_price"]]
    cr = df_catalog_returns[["cr_order_number", "cr_item_sk"]].copy()
    cr["_cr_marker"] = cudf.Series([1] * len(cr), dtype="int8")
    cs_j = cs.merge(cr, how="left", left_on=["cs_order_number", "cs_item_sk"], right_on=["cr_order_number", "cr_item_sk"])
    cs_j = cs_j[cs_j["_cr_marker"].isna()]
    cs_j = cs_j.merge(dd, left_on="cs_sold_date_sk", right_on="d_date_sk")
    cs_g = cs_j.groupby(["d_year", "cs_item_sk", "cs_bill_customer_sk"], as_index=False).agg({"cs_quantity": "sum", "cs_wholesale_cost": "sum", "cs_sales_price": "sum"})
    cs_g = cs_g.rename(columns={"d_year": "cs_sold_year", "cs_bill_customer_sk": "cs_customer_sk", "cs_quantity": "cs_qty", "cs_wholesale_cost": "cs_wc", "cs_sales_price": "cs_sp"})

    joined = ss_g.merge(ws_g, how="left", left_on=["ss_sold_year", "ss_item_sk", "ss_customer_sk"], right_on=["ws_sold_year", "ws_item_sk", "ws_customer_sk"])
    joined = joined.merge(cs_g, how="left", left_on=["ss_sold_year", "ss_item_sk", "ss_customer_sk"], right_on=["cs_sold_year", "cs_item_sk", "cs_customer_sk"])

    for col in ["ws_qty", "ws_wc", "ws_sp", "cs_qty", "cs_wc", "cs_sp"]:
        joined[col] = joined[col].fillna(0)

    ss_year_t = torch.as_tensor(joined["ss_sold_year"].astype("int64").to_cupy(), dtype=torch.int64)
    ss_item_t = torch.as_tensor(joined["ss_item_sk"].astype("int64").to_cupy(), dtype=torch.int64)
    ss_cust_t = torch.as_tensor(joined["ss_customer_sk"].astype("int64").to_cupy(), dtype=torch.int64)
    ss_qty_t = torch.as_tensor(joined["ss_qty"].astype("float64").to_cupy(), dtype=torch.float64)
    ss_wc_t = torch.as_tensor(joined["ss_wc"].astype("float64").to_cupy(), dtype=torch.float64)
    ss_sp_t = torch.as_tensor(joined["ss_sp"].astype("float64").to_cupy(), dtype=torch.float64)
    ws_qty_t = torch.as_tensor(joined["ws_qty"].astype("float64").to_cupy(), dtype=torch.float64)
    ws_wc_t = torch.as_tensor(joined["ws_wc"].astype("float64").to_cupy(), dtype=torch.float64)
    ws_sp_t = torch.as_tensor(joined["ws_sp"].astype("float64").to_cupy(), dtype=torch.float64)
    cs_qty_t = torch.as_tensor(joined["cs_qty"].astype("float64").to_cupy(), dtype=torch.float64)
    cs_wc_t = torch.as_tensor(joined["cs_wc"].astype("float64").to_cupy(), dtype=torch.float64)
    cs_sp_t = torch.as_tensor(joined["cs_sp"].astype("float64").to_cupy(), dtype=torch.float64)

    out = _query_core(ss_year_t, ss_item_t, ss_cust_t, ss_qty_t, ss_wc_t, ss_sp_t, ws_qty_t, ws_wc_t, ws_sp_t, cs_qty_t, cs_wc_t, cs_sp_t, int(target_year), int(top_n))
    out_year, out_item, out_cust, out_ratio, out_sqty, out_swc, out_ssp, out_oqty, out_owc, out_osp = out

    return cudf.DataFrame({
        "ss_sold_year": out_year,
        "ss_item_sk": out_item,
        "ss_customer_sk": out_cust,
        "ratio": out_ratio,
        "store_qty": out_sqty,
        "store_wholesale_cost": out_swc,
        "store_sales_price": out_ssp,
        "other_chan_qty": out_oqty,
        "other_chan_wholesale_cost": out_owc,
        "other_chan_sales_price": out_osp,
    })
