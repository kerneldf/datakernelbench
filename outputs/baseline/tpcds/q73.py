import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    ss_ticket_number: torch.Tensor,
    ss_customer_sk: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Group by (ss_ticket_number, ss_customer_sk), count rows, filter cnt BETWEEN 1 AND 5.
    Returns (ticket_numbers, customer_sks, cnts) for surviving groups.
    """
    # Combine the two int64 keys into a single int64 composite key for grouping.
    # ss_ticket_number can be large; use a tuple-style hash via torch.unique on stacked tensor.
    keys = torch.stack([ss_ticket_number, ss_customer_sk], dim=1)  # [N, 2]
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    counts = torch.zeros(unique_keys.shape[0], dtype=torch.int64, device=ss_ticket_number.device)
    counts.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))

    mask = (counts >= 1) & (counts <= 5)
    out_ticket = unique_keys[:, 0][mask]
    out_cust = unique_keys[:, 1][mask]
    out_cnt = counts[mask]
    return out_ticket, out_cust, out_cnt


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_start: int = 1999,
    d_dom_lo: int = 1,
    d_dom_hi: int = 2,
    hd_buy_potential_a: str = "Unknown",
    hd_buy_potential_b: str = ">10000",
    s_county_list: tuple = ("Orange County", "Bronx County", "Franklin Parish", "Williamson County"),
    cnt_lo: int = 1,
    cnt_hi: int = 5,
) -> cudf.DataFrame:
    """
    SQL: SELECT c_last_name, c_first_name, c_salutation, c_preferred_cust_flag,
                ss_ticket_number, cnt
         FROM (SELECT ss_ticket_number, ss_customer_sk, count(*) cnt
               FROM store_sales, date_dim, store, household_demographics
               WHERE store_sales.ss_sold_date_sk = date_dim.d_date_sk
                 AND store_sales.ss_store_sk = store.s_store_sk
                 AND store_sales.ss_hdemo_sk = household_demographics.hd_demo_sk
                 AND date_dim.d_dom BETWEEN 1 AND 2
                 AND (hd_buy_potential = 'Unknown' OR hd_buy_potential = '>10000')
                 AND hd_vehicle_count > 0
                 AND CASE WHEN hd_vehicle_count > 0 THEN (hd_dep_count*1.000)/hd_vehicle_count ELSE NULL END > 1
                 AND date_dim.d_year IN (1999, 2000, 2001)
                 AND store.s_county IN ('Orange County','Bronx County','Franklin Parish','Williamson County')
               GROUP BY ss_ticket_number, ss_customer_sk) dj,
              customer
         WHERE ss_customer_sk = c_customer_sk AND cnt BETWEEN 1 AND 5
         ORDER BY cnt DESC, c_last_name ASC;
    Description: Identifies frequent customers based on store sales tickets meeting various
                 demographic and geographic conditions, then joins with customer info.
    Params:
      d_year_start (int): base year (filter range = [d_year_start, d_year_start+2]).
      d_dom_lo, d_dom_hi (int): day-of-month range.
      hd_buy_potential_a/b (str): allowed buy potential values.
      s_county_list (tuple[str,...]): allowed counties.
      cnt_lo, cnt_hi (int): cnt filter range.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_hd = tables["household_demographics"]
    df_customer = tables["customer"]

    # Filter date_dim
    dd = df_date_dim[
        (df_date_dim["d_dom"] >= d_dom_lo)
        & (df_date_dim["d_dom"] <= d_dom_hi)
        & (df_date_dim["d_year"] >= d_year_start)
        & (df_date_dim["d_year"] <= d_year_start + 2)
    ][["d_date_sk"]]

    # Filter store
    st = df_store[df_store["s_county"].isin(list(s_county_list))][["s_store_sk"]]

    # Filter household_demographics
    hd = df_hd[
        ((df_hd["hd_buy_potential"] == hd_buy_potential_a) | (df_hd["hd_buy_potential"] == hd_buy_potential_b))
        & (df_hd["hd_vehicle_count"] > 0)
    ]
    # CASE WHEN hd_vehicle_count > 0 THEN dep/veh ELSE NULL END > 1
    ratio = hd["hd_dep_count"].astype("float64") / hd["hd_vehicle_count"].astype("float64")
    hd = hd[ratio > 1.0][["hd_demo_sk"]]

    # Joins on store_sales
    ss = df_store_sales[
        ["ss_sold_date_sk", "ss_store_sk", "ss_hdemo_sk", "ss_ticket_number", "ss_customer_sk"]
    ]
    ss = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss = ss.merge(st, left_on="ss_store_sk", right_on="s_store_sk")
    ss = ss.merge(hd, left_on="ss_hdemo_sk", right_on="hd_demo_sk")

    if len(ss) == 0:
        return cudf.DataFrame({
            "c_last_name": cudf.Series([], dtype="object"),
            "c_first_name": cudf.Series([], dtype="object"),
            "c_salutation": cudf.Series([], dtype="object"),
            "c_preferred_cust_flag": cudf.Series([], dtype="object"),
            "ss_ticket_number": cudf.Series([], dtype="int64"),
            "cnt": cudf.Series([], dtype="int64"),
        })

    ticket_t = torch.as_tensor(ss["ss_ticket_number"].astype("int64").to_cupy(), dtype=torch.int64)
    cust_t = torch.as_tensor(ss["ss_customer_sk"].astype("int64").to_cupy(), dtype=torch.int64)

    out_ticket, out_cust, out_cnt = _query_core(ticket_t, cust_t)

    # Apply cnt range filter
    mask = (out_cnt >= cnt_lo) & (out_cnt <= cnt_hi)
    out_ticket = out_ticket[mask]
    out_cust = out_cust[mask]
    out_cnt = out_cnt[mask]

    dj = cudf.DataFrame({
        "ss_ticket_number": out_ticket,
        "ss_customer_sk": out_cust,
        "cnt": out_cnt,
    })

    # Join with customer
    cust = df_customer[
        ["c_customer_sk", "c_last_name", "c_first_name", "c_salutation", "c_preferred_cust_flag"]
    ]
    result = dj.merge(cust, left_on="ss_customer_sk", right_on="c_customer_sk")

    # ORDER BY cnt DESC, c_last_name ASC
    result = result.sort_values(by=["cnt", "c_last_name"], ascending=[False, True])

    return result[[
        "c_last_name",
        "c_first_name",
        "c_salutation",
        "c_preferred_cust_flag",
        "ss_ticket_number",
        "cnt",
    ]].reset_index(drop=True)
