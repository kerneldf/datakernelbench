import torch
import cudf
import pandas as pd
import numpy as np
from typing import Tuple


def _query_core(
    d_dow: torch.Tensor,
    d_year: torch.Tensor,
    s_number_employees: torch.Tensor,
    hd_dep_count: torch.Tensor,
    hd_vehicle_count: torch.Tensor,
    dow_val: int,
    year_lo: int,
    year_hi: int,
    emp_lo: int,
    emp_hi: int,
    dep_count_val: int,
    vehicle_count_thr: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    date_mask = (d_dow == dow_val) & (d_year >= year_lo) & (d_year <= year_hi)
    store_mask = (s_number_employees >= emp_lo) & (s_number_employees <= emp_hi)
    hd_mask = (hd_dep_count == dep_count_val) | (hd_vehicle_count > vehicle_count_thr)
    return date_mask, store_mask, hd_mask


def run_query(
    tables: dict[str, cudf.DataFrame],
    dow_val: int = 1,
    year_lo: int = 1999,
    year_hi: int = 2001,
    emp_lo: int = 200,
    emp_hi: int = 295,
    dep_count_val: int = 6,
    vehicle_count_thr: int = 2,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT c_last_name, c_first_name, SUBSTRING(s_city,1,30), ss_ticket_number, amt, profit
         FROM (SELECT ss_ticket_number, ss_customer_sk, store.s_city,
                      sum(ss_coupon_amt) amt, sum(ss_net_profit) profit
               FROM store_sales, date_dim, store, household_demographics
               WHERE store_sales.ss_sold_date_sk = date_dim.d_date_sk
                 AND store_sales.ss_store_sk = store.s_store_sk
                 AND store_sales.ss_hdemo_sk = household_demographics.hd_demo_sk
                 AND (household_demographics.hd_dep_count = 6
                      OR household_demographics.hd_vehicle_count > 2)
                 AND date_dim.d_dow = 1
                 AND date_dim.d_year IN (1999, 2000, 2001)
                 AND store.s_number_employees BETWEEN 200 AND 295
               GROUP BY ss_ticket_number, ss_customer_sk, ss_addr_sk, store.s_city) ms,
              customer
         WHERE ss_customer_sk = c_customer_sk
         ORDER BY c_last_name, c_first_name, SUBSTRING(s_city,1,30), profit, ss_ticket_number
         LIMIT 100;
    Description: TPC-DS Q34-style: aggregate store sales by ticket+customer+addr+city,
                 join with customer, sort and return top 100.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_hd = tables["household_demographics"]
    df_customer = tables["customer"]

    d_dow_t = torch.as_tensor(df_date_dim["d_dow"].astype("int32").to_cupy())
    d_year_t = torch.as_tensor(df_date_dim["d_year"].astype("int32").to_cupy())
    s_emp_t = torch.as_tensor(df_store["s_number_employees"].astype("int32").to_cupy())
    hd_dep_t = torch.as_tensor(df_hd["hd_dep_count"].astype("int32").to_cupy())
    hd_veh_t = torch.as_tensor(df_hd["hd_vehicle_count"].astype("int32").to_cupy())

    date_mask_t, store_mask_t, hd_mask_t = _query_core(
        d_dow_t, d_year_t, s_emp_t, hd_dep_t, hd_veh_t,
        dow_val, year_lo, year_hi, emp_lo, emp_hi, dep_count_val, vehicle_count_thr,
    )

    date_mask = cudf.Series(date_mask_t)
    store_mask = cudf.Series(store_mask_t)
    hd_mask = cudf.Series(hd_mask_t)

    dd_filt = df_date_dim[date_mask][["d_date_sk"]]
    st_filt = df_store[store_mask][["s_store_sk", "s_city"]]
    hd_filt = df_hd[hd_mask][["hd_demo_sk"]]

    ss_cols = df_store_sales[[
        "ss_sold_date_sk", "ss_store_sk", "ss_hdemo_sk",
        "ss_ticket_number", "ss_customer_sk", "ss_addr_sk",
        "ss_coupon_amt", "ss_net_profit",
    ]]

    j1 = ss_cols.merge(dd_filt, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j2 = j1.merge(st_filt, left_on="ss_store_sk", right_on="s_store_sk")
    j3 = j2.merge(hd_filt, left_on="ss_hdemo_sk", right_on="hd_demo_sk")

    j3_pdf = j3[[
        "ss_ticket_number", "ss_customer_sk", "ss_addr_sk", "s_city",
        "ss_coupon_amt", "ss_net_profit",
    ]].to_pandas()

    gb = j3_pdf.groupby(
        ["ss_ticket_number", "ss_customer_sk", "ss_addr_sk", "s_city"],
        as_index=False,
        dropna=False,
    )
    amt_df = gb["ss_coupon_amt"].sum(min_count=1).rename(columns={"ss_coupon_amt": "amt"})
    profit_df = gb["ss_net_profit"].sum(min_count=1).rename(columns={"ss_net_profit": "profit"})
    grouped_pdf = amt_df.merge(
        profit_df,
        on=["ss_ticket_number", "ss_customer_sk", "ss_addr_sk", "s_city"],
        how="outer",
    )

    cust_pdf = df_customer[["c_customer_sk", "c_last_name", "c_first_name"]].to_pandas()

    joined_pdf = grouped_pdf.merge(
        cust_pdf, left_on="ss_customer_sk", right_on="c_customer_sk", how="inner"
    )

    def _sub30(x):
        if isinstance(x, str):
            return x[:30]
        return None

    joined_pdf["s_city_sub"] = joined_pdf["s_city"].map(_sub30)

    for c in ["c_last_name", "c_first_name"]:
        joined_pdf[c] = joined_pdf[c].astype(object).where(joined_pdf[c].notna(), None)

    sorted_pdf = joined_pdf.sort_values(
        by=["c_last_name", "c_first_name", "s_city_sub", "profit", "ss_ticket_number"],
        ascending=[True, True, True, True, True],
        na_position="first",
        kind="mergesort",
    ).head(top_n).reset_index(drop=True)

    # Build output with object dtype for strings (None instead of <NA>)
    def _to_obj_none(s: pd.Series) -> pd.Series:
        out = s.astype(object)
        return out.where(out.notna(), None)

    out_pdf = pd.DataFrame({
        "c_last_name": _to_obj_none(sorted_pdf["c_last_name"]),
        "c_first_name": _to_obj_none(sorted_pdf["c_first_name"]),
        'main."substring"(s_city, 1, 30)': _to_obj_none(sorted_pdf["s_city_sub"]),
        "ss_ticket_number": sorted_pdf["ss_ticket_number"].astype("int64"),
        "amt": sorted_pdf["amt"].astype("float64"),
        "profit": sorted_pdf["profit"].astype("float64"),
    })

    return out_pdf
