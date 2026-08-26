import torch
import cudf
import pandas as pd


def _query_core(
    ss_ticket_number: torch.Tensor,
    ss_customer_sk: torch.Tensor,
    cnt_lo: int,
    cnt_hi: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Group store_sales rows (already filtered & joined) by (ss_ticket_number, ss_customer_sk),
    count rows, then keep groups whose count is BETWEEN cnt_lo AND cnt_hi.
    Returns (ticket_numbers, customer_sks, cnts) for surviving groups.
    """
    # Combine the two int64 keys into a single int64 composite key (ticket << 32 | customer)
    # Both are non-negative customer/ticket surrogate keys; use safe combination.
    # Use sorting + run-length to get group counts.
    # Composite key: cast to int64, combine via large multiplier.
    big_mult = torch.tensor(10_000_000_000, dtype=torch.int64, device=ss_ticket_number.device)
    composite = ss_ticket_number.to(torch.int64) * big_mult + ss_customer_sk.to(torch.int64)

    sorted_comp, sort_idx = torch.sort(composite)
    n = sorted_comp.numel()
    if n == 0:
        empty_i64 = torch.empty(0, dtype=torch.int64, device=ss_ticket_number.device)
        return empty_i64, empty_i64, empty_i64

    # Find boundaries between groups
    diff = sorted_comp[1:] != sorted_comp[:-1]
    boundaries = torch.cat([
        torch.ones(1, dtype=torch.bool, device=sorted_comp.device),
        diff,
    ])
    group_start_idx = torch.nonzero(boundaries, as_tuple=False).squeeze(1)
    # Counts per group: difference between consecutive starts (last group goes to n)
    next_starts = torch.cat([
        group_start_idx[1:],
        torch.tensor([n], dtype=group_start_idx.dtype, device=group_start_idx.device),
    ])
    counts = next_starts - group_start_idx

    # Representative key per group
    rep_comp = sorted_comp[group_start_idx]
    rep_ticket = (rep_comp // big_mult).to(torch.int64)
    rep_customer = (rep_comp - rep_ticket * big_mult).to(torch.int64)

    keep = (counts >= cnt_lo) & (counts <= cnt_hi)
    return rep_ticket[keep], rep_customer[keep], counts[keep]


def run_query(
    tables: dict[str, cudf.DataFrame],
    county_val: str = "Williamson County",
    buy_pot_a: str = ">10000",
    buy_pot_b: str = "Unknown",
    year_lo: int = 1999,
    year_hi: int = 2001,
    dep_veh_ratio: float = 1.2,
    cnt_lo: int = 15,
    cnt_hi: int = 20,
) -> cudf.DataFrame:
    """
    SQL: SELECT c_last_name, c_first_name, c_salutation, c_preferred_cust_flag,
                ss_ticket_number, cnt
         FROM (SELECT ss_ticket_number, ss_customer_sk, count(*) cnt
               FROM store_sales, date_dim, store, household_demographics
               WHERE ss_sold_date_sk = d_date_sk
                 AND ss_store_sk = s_store_sk
                 AND ss_hdemo_sk = hd_demo_sk
                 AND (d_dom BETWEEN 1 AND 3 OR d_dom BETWEEN 25 AND 28)
                 AND (hd_buy_potential = '>10000' OR hd_buy_potential = 'Unknown')
                 AND hd_vehicle_count > 0
                 AND (CASE WHEN hd_vehicle_count>0
                           THEN (hd_dep_count*1.000)/hd_vehicle_count
                           ELSE NULL END) > 1.2
                 AND d_year IN (1999, 2000, 2001)
                 AND s_county = 'Williamson County'
               GROUP BY ss_ticket_number, ss_customer_sk) dn,
              customer
         WHERE ss_customer_sk = c_customer_sk
           AND cnt BETWEEN 15 AND 20
         ORDER BY c_last_name, c_first_name, c_salutation,
                  c_preferred_cust_flag DESC, ss_ticket_number;
    Description: TPC-DS Q34 — frequent shoppers in Williamson County, filtered by demographics,
                 day-of-month and year, returning customer info and basket counts.
    Params:
      county_val (str): store county filter literal.
      buy_pot_a, buy_pot_b (str): household buy_potential allowed values.
      year_lo, year_hi (int): inclusive year range for date_dim.
      dep_veh_ratio (float): hd_dep_count / hd_vehicle_count threshold.
      cnt_lo, cnt_hi (int): inclusive group count range.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_hd = tables["household_demographics"]
    df_customer = tables["customer"]

    # ---- Filter household_demographics
    hd_mask = (
        ((df_hd["hd_buy_potential"] == buy_pot_a) | (df_hd["hd_buy_potential"] == buy_pot_b))
        & (df_hd["hd_vehicle_count"] > 0)
    )
    hd_f = df_hd[hd_mask]
    # Apply ratio condition (vehicle_count > 0 already guaranteed)
    ratio = (hd_f["hd_dep_count"].astype("float64") * 1.0) / hd_f["hd_vehicle_count"].astype("float64")
    hd_f = hd_f[ratio > dep_veh_ratio][["hd_demo_sk"]]

    # ---- Filter store
    store_f = df_store[df_store["s_county"] == county_val][["s_store_sk"]]

    # ---- Filter date_dim
    d_dom = df_date_dim["d_dom"]
    d_year = df_date_dim["d_year"]
    dd_mask = (
        (((d_dom >= 1) & (d_dom <= 3)) | ((d_dom >= 25) & (d_dom <= 28)))
        & (d_year >= year_lo)
        & (d_year <= year_hi)
    )
    dd_f = df_date_dim[dd_mask][["d_date_sk"]]

    # ---- Project store_sales columns
    ss = df_store_sales[
        ["ss_sold_date_sk", "ss_store_sk", "ss_hdemo_sk", "ss_ticket_number", "ss_customer_sk"]
    ]

    # ---- Joins
    j = ss.merge(hd_f, left_on="ss_hdemo_sk", right_on="hd_demo_sk")
    j = j.merge(store_f, left_on="ss_store_sk", right_on="s_store_sk")
    j = j.merge(dd_f, left_on="ss_sold_date_sk", right_on="d_date_sk")

    # ---- Group + filter cnt via Torch core
    ticket_t = torch.as_tensor(j["ss_ticket_number"].astype("int64").to_cupy())
    cust_t = torch.as_tensor(j["ss_customer_sk"].astype("int64").to_cupy())

    rep_ticket, rep_customer, cnts = _query_core(ticket_t, cust_t, cnt_lo, cnt_hi)

    dn = cudf.DataFrame({
        "ss_ticket_number": rep_ticket,
        "ss_customer_sk": rep_customer,
        "cnt": cnts,
    })

    # ---- Join with customer
    cust_cols = df_customer[[
        "c_customer_sk",
        "c_last_name",
        "c_first_name",
        "c_salutation",
        "c_preferred_cust_flag",
    ]]
    out = dn.merge(cust_cols, left_on="ss_customer_sk", right_on="c_customer_sk")

    out = out[[
        "c_last_name",
        "c_first_name",
        "c_salutation",
        "c_preferred_cust_flag",
        "ss_ticket_number",
        "cnt",
    ]]

    # ---- Order: c_last_name ASC, c_first_name ASC, c_salutation ASC,
    #             c_preferred_cust_flag DESC, ss_ticket_number ASC (NULLS FIRST throughout)
    out = out.sort_values(
        by=[
            "c_last_name",
            "c_first_name",
            "c_salutation",
            "c_preferred_cust_flag",
            "ss_ticket_number",
        ],
        ascending=[True, True, True, False, True],
        na_position="first",
    ).reset_index(drop=True)

    return out
