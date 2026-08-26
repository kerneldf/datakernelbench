import torch
import cudf
import cupy as cp
from typing import Tuple


def _query_core(
    c_customer_sk: torch.Tensor,
    cd_gender_codes: torch.Tensor,
    cd_marital_codes: torch.Tensor,
    cd_education_codes: torch.Tensor,
    cd_purchase_estimate: torch.Tensor,
    cd_credit_codes: torch.Tensor,
    cd_dep_count: torch.Tensor,
    cd_dep_employed_count: torch.Tensor,
    cd_dep_college_count: torch.Tensor,
    ss_customers: torch.Tensor,
    ws_customers: torch.Tensor,
    cs_customers: torch.Tensor,
    top_n: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    def isin_sorted(values: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
        if lookup.numel() == 0:
            return torch.zeros_like(values, dtype=torch.bool)
        ls, _ = torch.sort(lookup)
        idx = torch.clamp(torch.searchsorted(ls, values), max=ls.shape[0] - 1)
        return ls[idx] == values

    has_ss = isin_sorted(c_customer_sk, ss_customers)
    has_ws = isin_sorted(c_customer_sk, ws_customers)
    has_cs = isin_sorted(c_customer_sk, cs_customers)
    mask = has_ss & (has_ws | has_cs)

    g_gender = cd_gender_codes[mask]
    g_marital = cd_marital_codes[mask]
    g_edu = cd_education_codes[mask]
    g_purchase = cd_purchase_estimate[mask]
    g_credit = cd_credit_codes[mask]
    g_dep = cd_dep_count[mask]
    g_dep_emp = cd_dep_employed_count[mask]
    g_dep_col = cd_dep_college_count[mask]

    if g_gender.shape[0] == 0:
        e = torch.empty(0, dtype=torch.int64, device=c_customer_sk.device)
        return e, e, e, e, e, e, e, e, e

    keys = torch.stack([
        g_gender.to(torch.int64),
        g_marital.to(torch.int64),
        g_edu.to(torch.int64),
        g_purchase.to(torch.int64),
        g_credit.to(torch.int64),
        g_dep.to(torch.int64),
        g_dep_emp.to(torch.int64),
        g_dep_col.to(torch.int64),
    ], dim=1)

    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    counts = torch.zeros(unique_keys.shape[0], dtype=torch.int64, device=keys.device)
    counts.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))

    limit = min(top_n, unique_keys.shape[0])
    unique_keys = unique_keys[:limit]
    counts = counts[:limit]

    return (
        unique_keys[:, 0].contiguous(),
        unique_keys[:, 1].contiguous(),
        unique_keys[:, 2].contiguous(),
        unique_keys[:, 3].contiguous(),
        unique_keys[:, 4].contiguous(),
        unique_keys[:, 5].contiguous(),
        unique_keys[:, 6].contiguous(),
        unique_keys[:, 7].contiguous(),
        counts,
    )


def _categorize(series: cudf.Series):
    cat = series.astype("category")
    codes = cat.cat.codes.astype("int32")
    categories = cat.cat.categories.to_pandas().tolist()
    return torch.as_tensor(codes.to_cupy()), categories


def _t_to_cudf(t: torch.Tensor) -> cudf.Series:
    if t.numel() == 0:
        return cudf.Series(cp.asarray([], dtype="int64"))
    return cudf.Series(cp.asarray(t.contiguous()))


def _decode(codes_tensor: torch.Tensor, cats: list) -> cudf.Series:
    codes_host = codes_tensor.cpu().numpy()
    if codes_host.size == 0:
        return cudf.Series([], dtype="object")
    result = []
    for c in codes_host:
        ci = int(c)
        if ci < 0 or ci >= len(cats):
            result.append(None)
        else:
            result.append(cats[ci])
    return cudf.Series(result, dtype="object")


def run_query(
    tables: dict[str, cudf.DataFrame],
    counties: tuple = ("Rush County", "Toole County", "Jefferson County", "Dona Ana County", "La Porte County"),
    d_year: int = 2002,
    d_moy_lo: int = 1,
    d_moy_hi: int = 4,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q10 - customer demographics breakdown filtered by county and sales-channel existence.
    Description: Joins customer with customer_address (county filter) and customer_demographics, filters
                 to customers having store_sales AND (web_sales OR catalog_sales) within d_year/d_moy
                 window, groups by 8 demographic columns; each count repeated as cnt1..cnt6.
    Params:
        counties (tuple[str]): ca_county filter values.
        d_year (int): year filter for date_dim.
        d_moy_lo (int): inclusive lower month-of-year.
        d_moy_hi (int): inclusive upper month-of-year.
        top_n (int): LIMIT value.
    """
    df_customer = tables["customer"]
    df_customer_address = tables["customer_address"]
    df_customer_demographics = tables["customer_demographics"]
    df_store_sales = tables["store_sales"]
    df_web_sales = tables["web_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_date_dim = tables["date_dim"]

    counties_list = list(counties)

    dd = df_date_dim[
        (df_date_dim["d_year"] == d_year)
        & (df_date_dim["d_moy"] >= d_moy_lo)
        & (df_date_dim["d_moy"] <= d_moy_hi)
    ][["d_date_sk"]]

    ca = df_customer_address[df_customer_address["ca_county"].isin(counties_list)][["ca_address_sk"]]

    c_ca = df_customer.merge(ca, left_on="c_current_addr_sk", right_on="ca_address_sk", how="inner")
    c_ca_cd = c_ca.merge(df_customer_demographics, left_on="c_current_cdemo_sk", right_on="cd_demo_sk", how="inner")

    ss = df_store_sales[["ss_customer_sk", "ss_sold_date_sk"]].merge(
        dd, left_on="ss_sold_date_sk", right_on="d_date_sk", how="inner"
    )
    ss_customers = ss["ss_customer_sk"].dropna().unique()

    ws = df_web_sales[["ws_bill_customer_sk", "ws_sold_date_sk"]].merge(
        dd, left_on="ws_sold_date_sk", right_on="d_date_sk", how="inner"
    )
    ws_customers = ws["ws_bill_customer_sk"].dropna().unique()

    cs = df_catalog_sales[["cs_ship_customer_sk", "cs_sold_date_sk"]].merge(
        dd, left_on="cs_sold_date_sk", right_on="d_date_sk", how="inner"
    )
    cs_customers = cs["cs_ship_customer_sk"].dropna().unique()

    gender_codes_t, gender_cats = _categorize(c_ca_cd["cd_gender"])
    marital_codes_t, marital_cats = _categorize(c_ca_cd["cd_marital_status"])
    edu_codes_t, edu_cats = _categorize(c_ca_cd["cd_education_status"])
    credit_codes_t, credit_cats = _categorize(c_ca_cd["cd_credit_rating"])

    c_customer_sk_t = torch.as_tensor(c_ca_cd["c_customer_sk"].astype("int64").to_cupy())
    purchase_t = torch.as_tensor(c_ca_cd["cd_purchase_estimate"].astype("int64").to_cupy())
    dep_t = torch.as_tensor(c_ca_cd["cd_dep_count"].astype("int64").to_cupy())
    dep_emp_t = torch.as_tensor(c_ca_cd["cd_dep_employed_count"].astype("int64").to_cupy())
    dep_col_t = torch.as_tensor(c_ca_cd["cd_dep_college_count"].astype("int64").to_cupy())

    ss_t = torch.as_tensor(ss_customers.astype("int64").to_cupy())
    ws_t = torch.as_tensor(ws_customers.astype("int64").to_cupy())
    cs_t = torch.as_tensor(cs_customers.astype("int64").to_cupy())

    (out_gender, out_marital, out_edu, out_purchase, out_credit,
     out_dep, out_dep_emp, out_dep_col, out_cnt) = _query_core(
        c_customer_sk_t,
        gender_codes_t.to(torch.int64),
        marital_codes_t.to(torch.int64),
        edu_codes_t.to(torch.int64),
        purchase_t,
        credit_codes_t.to(torch.int64),
        dep_t,
        dep_emp_t,
        dep_col_t,
        ss_t,
        ws_t,
        cs_t,
        top_n,
    )

    gender_s = _decode(out_gender, gender_cats)
    marital_s = _decode(out_marital, marital_cats)
    edu_s = _decode(out_edu, edu_cats)
    credit_s = _decode(out_credit, credit_cats)

    cnt_series = _t_to_cudf(out_cnt)
    purchase_series = _t_to_cudf(out_purchase)
    dep_series = _t_to_cudf(out_dep)
    dep_emp_series = _t_to_cudf(out_dep_emp)
    dep_col_series = _t_to_cudf(out_dep_col)

    result = cudf.DataFrame({
        "cd_gender": gender_s,
        "cd_marital_status": marital_s,
        "cd_education_status": edu_s,
        "cnt1": cnt_series,
        "cd_purchase_estimate": purchase_series,
        "cnt2": cnt_series,
        "cd_credit_rating": credit_s,
        "cnt3": cnt_series,
        "cd_dep_count": dep_series,
        "cnt4": cnt_series,
        "cd_dep_employed_count": dep_emp_series,
        "cnt5": cnt_series,
        "cd_dep_college_count": dep_col_series,
        "cnt6": cnt_series,
    })

    return result
