import torch
import cudf
import cupy as cp
import pandas as pd
from typing import Tuple


def _query_core(
    ticket: torch.Tensor,
    customer_sk: torch.Tensor,
    addr_sk: torch.Tensor,
    bought_city_id: torch.Tensor,
    ext_sales_price: torch.Tensor,
    ext_list_price: torch.Tensor,
    ext_tax: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = ticket.shape[0]
    if n == 0:
        empty_i64 = torch.empty(0, dtype=torch.int64, device=ticket.device)
        empty_f64 = torch.empty(0, dtype=torch.float64, device=ticket.device)
        return empty_i64, empty_i64, empty_i64, empty_i64, empty_f64, empty_f64, empty_f64

    keys = torch.stack([ticket, customer_sk, addr_sk, bought_city_id], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    g = unique_keys.shape[0]

    sum_sales = torch.zeros(g, dtype=torch.float64, device=ticket.device)
    sum_list = torch.zeros(g, dtype=torch.float64, device=ticket.device)
    sum_tax = torch.zeros(g, dtype=torch.float64, device=ticket.device)
    sum_sales.scatter_add_(0, inverse, ext_sales_price)
    sum_list.scatter_add_(0, inverse, ext_list_price)
    sum_tax.scatter_add_(0, inverse, ext_tax)

    return (
        unique_keys[:, 0].contiguous(),
        unique_keys[:, 1].contiguous(),
        unique_keys[:, 2].contiguous(),
        unique_keys[:, 3].contiguous(),
        sum_sales,
        sum_list,
        sum_tax,
    )


def _t2cp(t: torch.Tensor) -> cp.ndarray:
    return cp.from_dlpack(torch.utils.dlpack.to_dlpack(t.contiguous()))


def _empty_result() -> cudf.DataFrame:
    return cudf.DataFrame(
        {
            "c_last_name": cudf.Series([], dtype="object"),
            "c_first_name": cudf.Series([], dtype="object"),
            "ca_city": cudf.Series([], dtype="object"),
            "bought_city": cudf.Series([], dtype="object"),
            "ss_ticket_number": cudf.Series([], dtype="int64"),
            "extended_price": cudf.Series([], dtype="float64"),
            "extended_tax": cudf.Series([], dtype="float64"),
            "list_price": cudf.Series([], dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_list: tuple[int, ...] = (1999, 2000, 2001),
    d_dom_lo: int = 1,
    d_dom_hi: int = 2,
    hd_dep_count_val: int = 4,
    hd_vehicle_count_val: int = 3,
    s_city_list: tuple[str, ...] = ("Fairview", "Midway"),
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q68.
    Description: Aggregate store_sales to ticket level (with bought_city) joined to customer
                 and current address; keep rows where current city differs from bought city;
                 order by c_last_name (NULLS FIRST), ss_ticket_number (NULLS FIRST); LIMIT top_n.
    Params: see signature.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_hd = tables["household_demographics"]
    df_ca = tables["customer_address"]
    df_customer = tables["customer"]

    dd = df_date_dim[
        (df_date_dim["d_dom"] >= d_dom_lo)
        & (df_date_dim["d_dom"] <= d_dom_hi)
        & (df_date_dim["d_year"].isin(list(d_year_list)))
    ][["d_date_sk"]]

    st = df_store[df_store["s_city"].isin(list(s_city_list))][["s_store_sk"]]

    hd = df_hd[
        (df_hd["hd_dep_count"] == hd_dep_count_val)
        | (df_hd["hd_vehicle_count"] == hd_vehicle_count_val)
    ][["hd_demo_sk"]]

    ss = df_store_sales[
        [
            "ss_sold_date_sk",
            "ss_store_sk",
            "ss_hdemo_sk",
            "ss_addr_sk",
            "ss_ticket_number",
            "ss_customer_sk",
            "ss_ext_sales_price",
            "ss_ext_list_price",
            "ss_ext_tax",
        ]
    ]
    ss = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss = ss.merge(st, left_on="ss_store_sk", right_on="s_store_sk")
    ss = ss.merge(hd, left_on="ss_hdemo_sk", right_on="hd_demo_sk")

    ca_b = df_ca[["ca_address_sk", "ca_city"]].rename(columns={"ca_city": "bought_city"})
    ss = ss.merge(ca_b, left_on="ss_addr_sk", right_on="ca_address_sk")

    if len(ss) == 0:
        return _empty_result()

    ss = ss.dropna(subset=["ss_ticket_number", "ss_customer_sk", "ss_addr_sk", "bought_city"])
    for c in ["ss_ext_sales_price", "ss_ext_list_price", "ss_ext_tax"]:
        ss[c] = ss[c].fillna(0)

    if len(ss) == 0:
        return _empty_result()

    bc_cat = ss["bought_city"].astype("category")
    bc_codes = bc_cat.cat.codes.astype("int64")
    bc_categories = bc_cat.cat.categories

    ticket_t = torch.as_tensor(ss["ss_ticket_number"].astype("int64").to_cupy())
    cust_t = torch.as_tensor(ss["ss_customer_sk"].astype("int64").to_cupy())
    addr_t = torch.as_tensor(ss["ss_addr_sk"].astype("int64").to_cupy())
    bcity_t = torch.as_tensor(bc_codes.to_cupy())
    sales_t = torch.as_tensor(ss["ss_ext_sales_price"].astype("float64").to_cupy())
    list_t = torch.as_tensor(ss["ss_ext_list_price"].astype("float64").to_cupy())
    tax_t = torch.as_tensor(ss["ss_ext_tax"].astype("float64").to_cupy())

    (
        g_ticket,
        g_cust,
        g_addr,
        g_bcity,
        s_sales,
        s_list,
        s_tax,
    ) = _query_core(ticket_t, cust_t, addr_t, bcity_t, sales_t, list_t, tax_t)

    dn = cudf.DataFrame(
        {
            "ss_ticket_number": cudf.Series(_t2cp(g_ticket)),
            "ss_customer_sk": cudf.Series(_t2cp(g_cust)),
            "ss_addr_sk": cudf.Series(_t2cp(g_addr)),
            "_bcity_code": cudf.Series(_t2cp(g_bcity)),
            "extended_price": cudf.Series(_t2cp(s_sales)),
            "list_price": cudf.Series(_t2cp(s_list)),
            "extended_tax": cudf.Series(_t2cp(s_tax)),
        }
    )

    bc_lookup = cudf.DataFrame(
        {
            "_bcity_code": cudf.Series(cp.arange(len(bc_categories), dtype=cp.int64)),
            "bought_city": cudf.Series(bc_categories).astype("str"),
        }
    )
    dn = dn.merge(bc_lookup, on="_bcity_code").drop(columns=["_bcity_code"])

    cust_proj = df_customer[
        ["c_customer_sk", "c_current_addr_sk", "c_last_name", "c_first_name"]
    ]
    res = dn.merge(cust_proj, left_on="ss_customer_sk", right_on="c_customer_sk")

    ca_c = df_ca[["ca_address_sk", "ca_city"]]
    res = res.merge(ca_c, left_on="c_current_addr_sk", right_on="ca_address_sk")

    res = res[res["ca_city"] != res["bought_city"]]

    if len(res) == 0:
        return _empty_result()

    # Use pandas for a stable, deterministic NULLS-FIRST ASC sort matching DuckDB.
    pdf = res.to_pandas()
    pdf = pdf.sort_values(
        by=["c_last_name", "ss_ticket_number"],
        ascending=[True, True],
        na_position="first",
        kind="mergesort",
    ).head(top_n).reset_index(drop=True)

    out_pdf = pd.DataFrame(
        {
            "c_last_name": pdf["c_last_name"],
            "c_first_name": pdf["c_first_name"],
            "ca_city": pdf["ca_city"],
            "bought_city": pdf["bought_city"],
            "ss_ticket_number": pdf["ss_ticket_number"],
            "extended_price": pdf["extended_price"],
            "extended_tax": pdf["extended_tax"],
            "list_price": pdf["list_price"],
        }
    )
    return cudf.from_pandas(out_pdf)
