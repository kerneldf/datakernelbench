```python
import torch
import cudf
from typing import Tuple


def _query_core(
    cs_quantity: torch.Tensor,
    cs_list_price: torch.Tensor,
    cs_customer_idx: torch.Tensor,
    ws_quantity: torch.Tensor,
    ws_list_price: torch.Tensor,
    ws_customer_idx: torch.Tensor,
    n_customers: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cs_sales = cs_quantity.to(torch.float64) * cs_list_price.to(torch.float64)
    ws_sales = ws_quantity.to(torch.float64) * ws_list_price.to(torch.float64)
    if cs_sales.numel() > 0:
        device = cs_sales.device
    elif ws_sales.numel() > 0:
        device = ws_sales.device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cs_agg = torch.zeros(n_customers, dtype=torch.float64, device=device)
    cs_cnt = torch.zeros(n_customers, dtype=torch.int64, device=device)
    if cs_sales.numel() > 0:
        ci = cs_customer_idx.to(device)
        cs_agg.scatter_add_(0, ci, cs_sales.to(device))
        cs_cnt.scatter_add_(0, ci, torch.ones_like(ci))
    ws_agg = torch.zeros(n_customers, dtype=torch.float64, device=device)
    ws_cnt = torch.zeros(n_customers, dtype=torch.int64, device=device)
    if ws_sales.numel() > 0:
        wi = ws_customer_idx.to(device)
        ws_agg.scatter_add_(0, wi, ws_sales.to(device))
        ws_cnt.scatter_add_(0, wi, torch.ones_like(wi))
    cs_idx = torch.nonzero(cs_cnt > 0, as_tuple=False).squeeze(1)
    ws_idx = torch.nonzero(ws_cnt > 0, as_tuple=False).squeeze(1)
    idx_all = torch.cat([cs_idx, ws_idx])
    sales_all = torch.cat([cs_agg[cs_idx], ws_agg[ws_idx]])
    src_all = torch.cat([
        torch.zeros(cs_idx.numel(), dtype=torch.int8, device=device),
        torch.ones(ws_idx.numel(), dtype=torch.int8, device=device),
    ])
    return idx_all, sales_all, src_all


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_lo: int = 2000,
    d_year_hi: int = 2003,
    d_year_filter: int = 2000,
    d_moy_filter: int = 2,
    cnt_threshold: int = 4,
    sales_ratio: float = 0.5,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q23 frequent_ss_items + best_ss_customer + UNION ALL of catalog/web sales,
         ORDER BY c_last_name, c_first_name, sales NULLS FIRST LIMIT 100.
    Description: Top customers by combined catalog+web sales restricted by frequent items
                 and best store-sales customers.
    Params:
        d_year_lo, d_year_hi: year range for frequent items / max_store_sales CTEs.
        d_year_filter, d_moy_filter: date filter for catalog/web sales.
        cnt_threshold: HAVING count(*) > cnt_threshold for frequent items.
        sales_ratio: ratio for best_ss_customer HAVING.
        top_n: LIMIT N.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_item = tables["item"]
    df_customer = tables["customer"]
    df_catalog_sales = tables["catalog_sales"]
    df_web_sales = tables["web_sales"]

    empty_result = cudf.DataFrame({
        "c_last_name": cudf.Series([], dtype="object"),
        "c_first_name": cudf.Series([], dtype="object"),
        "sales": cudf.Series([], dtype="float64"),
    })

    # frequent_ss_items
    dd_yr = df_date_dim[
        (df_date_dim["d_year"] >= d_year_lo) & (df_date_dim["d_year"] <= d_year_hi)
    ][["d_date_sk", "d_date"]]
    ss_proj = df_store_sales[["ss_sold_date_sk", "ss_item_sk"]]
    ss_dd = ss_proj.merge(dd_yr, left_on="ss_sold_date_sk", right_on="d_date_sk")
    item_proj = df_item[["i_item_sk", "i_item_desc"]].copy()
    item_proj["itemdesc"] = item_proj["i_item_desc"].str.slice(0, 30)
    item_proj = item_proj[["i_item_sk", "itemdesc"]]
    ss_dd_item = ss_dd.merge(item_proj, left_on="ss_item_sk", right_on="i_item_sk")
    grp = ss_dd_item.groupby(["itemdesc", "i_item_sk", "d_date"]).size().reset_index()
    cnt_col = [c for c in grp.columns if c not in ("itemdesc", "i_item_sk", "d_date")][0]
    grp = grp.rename(columns={cnt_col: "cnt"})
    freq_items = grp[grp["cnt"] > cnt_threshold]["i_item_sk"].unique()
    freq_items_df = cudf.DataFrame({"item_sk": freq_items})
    if len(freq_items_df) == 0:
        return empty_result

    # max_store_sales
    ss_full = df_store_sales[
        ["ss_customer_sk", "ss_sold_date_sk", "ss_quantity", "ss_sales_price"]
    ]
    dd_yr_only = df_date_dim[
        (df_date_dim["d_year"] >= d_year_lo) & (df_date_dim["d_year"] <= d_year_hi)
    ][["d_date_sk"]]
    ss_yr = ss_full.merge(dd_yr_only, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss_yr["csales"] = (
        ss_yr["ss_quantity"].astype("float64") * ss_yr["ss_sales_price"].astype("float64")
    )
    cust_csales = ss_yr.groupby("ss_customer_sk")["csales"].sum().reset_index()
    if len(cust_csales) == 0:
        return empty_result
    tpcds_cmax = float(cust_csales["csales"].max())

    # best_ss_customer
    ss_all = df_store_sales[["ss_customer_sk", "ss_quantity", "ss_sales_price"]].copy()
    ss_all = ss_all.merge(
        df_customer[["c_customer_sk"]],
        left_on="ss_customer_sk",
        right_on="c_customer_sk",
    )
    ss_all["sales_v"] = (
        ss_all["ss_quantity"].astype("float64") * ss_all["ss_sales_price"].astype("float64")
    )
    best_grp = ss_all.groupby("c_customer_sk")["sales_v"].sum().reset_index()
    threshold = sales_ratio * tpcds_cmax
    best_customers = best_grp[best_grp["sales_v"] > threshold][["c_customer_sk"]]
    if len(best_customers) == 0:
        return empty_result

    cust_full = df_customer[["c_customer_sk", "c_last_name", "c_first_name"]]
    best_cust = cust_full.merge(best_customers, on="c_customer_sk").reset_index(drop=True)
    n_customers = len(best_cust)
    if n_customers == 0:
        return empty_result
    best_cust["cust_idx"] = cudf.Series(list(range(n_customers))).astype("int64")

    dd_my = df_date_dim[
        (df_date_dim["d_year"] == d_year_filter)
        & (df_date_dim["d_moy"] == d_moy_filter)
    ][["d_date_sk"]]

    cs = df_catalog_sales[
        ["cs_sold_date_sk", "cs_item_sk", "cs_bill_customer_sk", "cs_quantity", "cs_list_price"]
    ]
    cs = cs.merge(dd_my, left_on="cs_sold_date_sk", right_on="d_date_sk")
    cs = cs.merge(freq_items_df, left_on="cs_item_sk", right_on="item_sk")
    cs = cs.merge(
        best_cust[["c_customer_sk", "cust_idx"]],
        left_on="cs_bill_customer_sk",
        right_on="c_customer_sk",
    )

    ws = df_web_sales[
        ["ws_sold_date_sk", "ws_item_sk", "ws_bill_customer_sk", "ws_quantity", "ws_list_price"]
    ]
    ws = ws.merge(dd_my, left_on="ws_sold_date_sk", right_on="d_date_sk")
    ws = ws.merge(freq_items_df, left_on="ws_item_sk", right_on="item_sk")
    ws = ws.merge(
        best_cust[["c_customer_sk", "cust_idx"]],
        left_on="ws_bill_customer_sk",
        right_on="c_customer_sk",
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if len(cs) > 0:
        cs_q_t = torch.as_tensor(cs["cs_quantity"].to_cupy(), dtype=torch.float64)
        cs_p_t = torch.as_tensor(cs["cs_list_price"].to_cupy(), dtype=torch.float64)
        cs_idx_t = torch.as_tensor(cs["cust_idx"].to_cupy(), dtype=torch.int64)
    else:
        cs_q_t = torch.zeros(0, dtype=torch.float64, device=device)
        cs_p_t = torch.zeros(0, dtype=torch.float64, device=device)
        cs_idx_t = torch.zeros(0, dtype=torch.int64, device=device)
    if len(ws) > 0:
        ws_q_t = torch.as_tensor(ws["ws_quantity"].to_cupy(), dtype=torch.float64)
        ws_p_t = torch.as_tensor(ws["ws_list_price"].to_cupy(), dtype=torch.float64)
        ws_idx_t = torch.as_tensor(ws["cust_idx"].to_cupy(), dtype=torch.int64)
    else:
        ws_q_t = torch.zeros(0, dtype=torch.float64, device=device)
        ws_p_t = torch.zeros(0, dtype=torch.float64, device=device)
        ws_idx_t = torch.zeros(0, dtype=torch.int64, device=device)

    idx_all, sales_all, src_all = _query_core(
        cs_q_t, cs_p_t, cs_idx_t, ws_q_t, ws_p_t, ws_idx_t, n_customers
    )

    if idx_all.numel() == 0:
        return empty_result

    res_df = cudf.DataFrame({
        "cust_idx": cudf.Series(idx_all).astype("int64"),
        "sales": cudf.Series(sales_all).astype("float64"),
    })
    name_df = best_cust[["cust_idx", "c_last_name", "
