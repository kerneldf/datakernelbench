import torch
import cudf
from typing import Tuple


def _query_core(
    ss_ticket_number: torch.Tensor,
    ss_customer_sk: torch.Tensor,
    ss_addr_sk: torch.Tensor,
    ca_city_codes: torch.Tensor,
    ss_coupon_amt: torch.Tensor,
    ss_net_profit: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = ss_ticket_number.shape[0]
    if n == 0:
        empty_i64 = torch.empty(0, dtype=torch.int64, device=ss_ticket_number.device)
        empty_f64 = torch.empty(0, dtype=torch.float64, device=ss_ticket_number.device)
        return empty_i64, empty_i64, empty_i64, empty_f64, empty_f64

    t = ss_ticket_number.to(torch.int64)
    c = ss_customer_sk.to(torch.int64)
    a = ss_addr_sk.to(torch.int64)
    city = ca_city_codes.to(torch.int64)

    order = torch.argsort(city, stable=True)
    t = t[order]; c = c[order]; a = a[order]; city = city[order]
    coup = ss_coupon_amt[order]; prof = ss_net_profit[order]

    order = torch.argsort(a, stable=True)
    t = t[order]; c = c[order]; a = a[order]; city = city[order]
    coup = coup[order]; prof = prof[order]

    order = torch.argsort(c, stable=True)
    t = t[order]; c = c[order]; a = a[order]; city = city[order]
    coup = coup[order]; prof = prof[order]

    order = torch.argsort(t, stable=True)
    t = t[order]; c = c[order]; a = a[order]; city = city[order]
    coup = coup[order]; prof = prof[order]

    if n == 1:
        new_grp = torch.ones(1, dtype=torch.bool, device=t.device)
    else:
        diff = (
            (t[1:] != t[:-1])
            | (c[1:] != c[:-1])
            | (a[1:] != a[:-1])
            | (city[1:] != city[:-1])
        )
        new_grp = torch.cat([torch.ones(1, dtype=torch.bool, device=t.device), diff])

    grp_ids = torch.cumsum(new_grp.to(torch.int64), dim=0) - 1
    num_groups = int(grp_ids[-1].item()) + 1

    # Treat NaN as 0 for SUM (SQL ignores NULLs)
    coup_f = coup.to(torch.float64)
    prof_f = prof.to(torch.float64)
    coup_f = torch.where(torch.isnan(coup_f), torch.zeros_like(coup_f), coup_f)
    prof_f = torch.where(torch.isnan(prof_f), torch.zeros_like(prof_f), prof_f)

    amt = torch.zeros(num_groups, dtype=torch.float64, device=t.device)
    profit = torch.zeros(num_groups, dtype=torch.float64, device=t.device)
    amt.index_add_(0, grp_ids, coup_f)
    profit.index_add_(0, grp_ids, prof_f)

    first_idx = torch.nonzero(new_grp, as_tuple=False).squeeze(1)
    g_ticket = t[first_idx]
    g_cust = c[first_idx]
    g_city = city[first_idx]

    return g_ticket, g_cust, g_city, amt, profit


def run_query(
    tables: dict,
    hd_dep_count_val: int = 4,
    hd_vehicle_count_val: int = 3,
    dow_a: int = 6,
    dow_b: int = 0,
    year_base: int = 1999,
    s_city_a: str = "Fairview",
    s_city_b: str = "Midway",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q68
    Description: Aggregates store_sales by ticket/customer/addr/city under
                 weekend + city + household predicates, then joins with customer
                 and current address requiring different city. Top-100 ordered.
    Params: see function signature.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_hd = tables["household_demographics"]
    df_ca = tables["customer_address"]
    df_customer = tables["customer"]

    dd = df_date_dim[
        (df_date_dim["d_dow"].isin([dow_a, dow_b]))
        & (df_date_dim["d_year"].isin([year_base, year_base + 1, year_base + 2]))
    ][["d_date_sk"]]

    st = df_store[df_store["s_city"].isin([s_city_a, s_city_b])][["s_store_sk"]]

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
            "ss_coupon_amt",
            "ss_net_profit",
        ]
    ].dropna(subset=["ss_sold_date_sk", "ss_store_sk", "ss_hdemo_sk",
                     "ss_addr_sk", "ss_customer_sk"])

    # Fill NaN in measure columns with 0 (SUM ignores NULLs in SQL)
    ss = ss.assign(
        ss_coupon_amt=ss["ss_coupon_amt"].fillna(0),
        ss_net_profit=ss["ss_net_profit"].fillna(0),
    )

    j = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j = j.merge(st, left_on="ss_store_sk", right_on="s_store_sk")
    j = j.merge(hd, left_on="ss_hdemo_sk", right_on="hd_demo_sk")

    ca_for_join = df_ca[["ca_address_sk", "ca_city"]].dropna(subset=["ca_city"])
    j = j.merge(ca_for_join, left_on="ss_addr_sk", right_on="ca_address_sk")

    unique_cities_series = j["ca_city"].unique()
    n_cities = len(unique_cities_series)
    code_lookup = cudf.DataFrame({
        "ca_city": unique_cities_series,
        "_code": cudf.Series(range(n_cities), dtype="int64"),
    })
    j_with_code = j.merge(code_lookup, on="ca_city", how="left")

    ss_ticket_t = torch.as_tensor(j_with_code["ss_ticket_number"].astype("int64").to_cupy())
    ss_cust_t = torch.as_tensor(j_with_code["ss_customer_sk"].astype("int64").to_cupy())
    ss_addr_t = torch.as_tensor(j_with_code["ss_addr_sk"].astype("int64").to_cupy())
    city_code_t = torch.as_tensor(j_with_code["_code"].astype("int64").to_cupy(), dtype=torch.int64)
    coup_t = torch.as_tensor(j_with_code["ss_coupon_amt"].astype("float64").to_cupy(), dtype=torch.float64)
    prof_t = torch.as_tensor(j_with_code["ss_net_profit"].astype("float64").to_cupy(), dtype=torch.float64)

    g_ticket, g_cust, g_city_code, g_amt, g_profit = _query_core(
        ss_ticket_t, ss_cust_t, ss_addr_t, city_code_t, coup_t, prof_t
    )

    dn = cudf.DataFrame({
        "ss_ticket_number": cudf.Series(g_ticket.cpu().numpy()).astype("int64"),
        "ss_customer_sk": cudf.Series(g_cust.cpu().numpy()).astype("int64"),
        "_code": cudf.Series(g_city_code.cpu().numpy()).astype("int64"),
        "amt": cudf.Series(g_amt.cpu().numpy()).astype("float64"),
        "profit": cudf.Series(g_profit.cpu().numpy()).astype("float64"),
    })
    code_to_city = code_lookup.rename(columns={"ca_city": "bought_city"})
    dn = dn.merge(code_to_city, on="_code", how="left")
    dn = dn[["ss_ticket_number", "ss_customer_sk", "bought_city", "amt", "profit"]]

    cust = df_customer[["c_customer_sk", "c_current_addr_sk", "c_last_name", "c_first_name"]]
    cust = cust.dropna(subset=["c_current_addr_sk"])
    res = dn.merge(cust, left_on="ss_customer_sk", right_on="c_customer_sk")

    cur_addr = df_ca[["ca_address_sk", "ca_city"]].dropna(subset=["ca_city"])
    res = res.merge(cur_addr, left_on="c_current_addr_sk", right_on="ca_address_sk")

    res = res[res["ca_city"] != res["bought_city"]]

    res = res.sort_values(
        by=["c_last_name", "c_first_name", "ca_city", "bought_city", "ss_ticket_number"],
        na_position="first",
    ).head(limit)

    return res[
        [
            "c_last_name",
            "c_first_name",
            "ca_city",
            "bought_city",
            "ss_ticket_number",
            "amt",
            "profit",
        ]
    ].reset_index(drop=True)
