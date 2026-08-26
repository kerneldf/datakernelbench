import torch
import cudf
from typing import Tuple


def _query_core(
    ss_quantity: torch.Tensor,
    ss_ext_sales_price: torch.Tensor,
    ss_ext_wholesale_cost: torch.Tensor,
    ss_sales_price: torch.Tensor,
    ss_net_profit: torch.Tensor,
    cd_marital_status_code: torch.Tensor,
    cd_education_status_code: torch.Tensor,
    hd_dep_count: torch.Tensor,
    ca_state_code: torch.Tensor,
    m_code: int,
    s_code: int,
    w_code: int,
    adv_code: int,
    col_code: int,
    yr2_code: int,
    tx_code: int,
    oh_code: int,
    or_code: int,
    nm_code: int,
    ky_code: int,
    va_code: int,
    ms_code: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cond1 = (
        (hd_dep_count == 3)
        & (ss_sales_price >= 100.0)
        & (ss_sales_price <= 150.0)
        & (cd_marital_status_code == m_code)
        & (cd_education_status_code == adv_code)
    )
    cond2 = (
        (hd_dep_count == 1)
        & (ss_sales_price >= 50.0)
        & (ss_sales_price <= 100.0)
        & (cd_marital_status_code == s_code)
        & (cd_education_status_code == col_code)
    )
    cond3 = (
        (hd_dep_count == 1)
        & (ss_sales_price >= 150.0)
        & (ss_sales_price <= 200.0)
        & (cd_marital_status_code == w_code)
        & (cd_education_status_code == yr2_code)
    )
    demo_mask = cond1 | cond2 | cond3

    addr1 = (
        (ss_net_profit >= 100.0)
        & (ss_net_profit <= 200.0)
        & ((ca_state_code == tx_code) | (ca_state_code == oh_code))
    )
    addr2 = (
        (ss_net_profit >= 150.0)
        & (ss_net_profit <= 300.0)
        & ((ca_state_code == or_code) | (ca_state_code == nm_code) | (ca_state_code == ky_code))
    )
    addr3 = (
        (ss_net_profit >= 50.0)
        & (ss_net_profit <= 250.0)
        & ((ca_state_code == va_code) | (ca_state_code == tx_code) | (ca_state_code == ms_code))
    )
    addr_mask = addr1 | addr2 | addr3

    mask = demo_mask & addr_mask

    q = ss_quantity[mask].to(torch.float64)
    esp = ss_ext_sales_price[mask]
    ewc = ss_ext_wholesale_cost[mask]

    avg1 = q.mean()
    avg2 = esp.mean()
    avg3 = ewc.mean()
    sum_ewc = ewc.sum()
    return avg1, avg2, avg3, sum_ewc


def _encode_series(series: cudf.Series, mapping: dict) -> cudf.Series:
    """Encode a string series to int32 codes using a mapping (unknown -> -1)."""
    # Initialize with -1 (unknown)
    n = len(series)
    out = cudf.Series([-1] * n, dtype="int32").reset_index(drop=True)
    s = series.reset_index(drop=True)
    for k, v in mapping.items():
        out[s == k] = v
    return out.astype("int32")


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_val: int = 2001,
) -> cudf.DataFrame:
    """
    SQL: SELECT avg(ss_quantity), avg(ss_ext_sales_price), avg(ss_ext_wholesale_cost),
                sum(ss_ext_wholesale_cost)
         FROM store_sales, store, customer_demographics, household_demographics,
              customer_address, date_dim
         WHERE s_store_sk = ss_store_sk
           AND ss_sold_date_sk = d_date_sk
           AND d_year = 2001
           AND <demographics OR-block>
           AND <address OR-block>;
    Description: TPC-DS Q48 - aggregates store sales statistics filtered by joined
                 customer demographics, household demographics, and customer address
                 with multiple OR-conditions.
    Params:
        d_year_val (int): year filter for date_dim.
    """
    df_ss = tables["store_sales"]
    df_s = tables["store"]
    df_cd = tables["customer_demographics"]
    df_hd = tables["household_demographics"]
    df_ca = tables["customer_address"]
    df_dd = tables["date_dim"]

    dd = df_dd[df_dd["d_year"] == d_year_val][["d_date_sk"]]
    ca = df_ca[df_ca["ca_country"] == "United States"][["ca_address_sk", "ca_state"]]

    ss = df_ss[
        [
            "ss_store_sk",
            "ss_sold_date_sk",
            "ss_hdemo_sk",
            "ss_cdemo_sk",
            "ss_sales_price",
            "ss_addr_sk",
            "ss_net_profit",
            "ss_quantity",
            "ss_ext_sales_price",
            "ss_ext_wholesale_cost",
        ]
    ]
    j = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j = j.merge(ca, left_on="ss_addr_sk", right_on="ca_address_sk")
    j = j.merge(df_s[["s_store_sk"]], left_on="ss_store_sk", right_on="s_store_sk")
    j = j.merge(
        df_cd[["cd_demo_sk", "cd_marital_status", "cd_education_status"]],
        left_on="ss_cdemo_sk",
        right_on="cd_demo_sk",
    )
    j = j.merge(
        df_hd[["hd_demo_sk", "hd_dep_count"]],
        left_on="ss_hdemo_sk",
        right_on="hd_demo_sk",
    )
    j = j.reset_index(drop=True)

    marital_map = {"M": 1, "S": 2, "W": 3}
    edu_map = {"Advanced Degree": 1, "College": 2, "2 yr Degree": 3}
    state_map = {
        "TX": 1, "OH": 2, "OR": 3, "NM": 4,
        "KY": 5, "VA": 6, "MS": 7,
    }

    cd_marital_codes = _encode_series(j["cd_marital_status"], marital_map)
    cd_edu_codes = _encode_series(j["cd_education_status"], edu_map)
    ca_state_codes = _encode_series(j["ca_state"], state_map)

    avg1_t, avg2_t, avg3_t, sum_ewc_t = _query_core(
        torch.as_tensor(j["ss_quantity"].astype("int64").to_cupy()),
        torch.as_tensor(j["ss_ext_sales_price"].astype("float64").to_cupy()),
        torch.as_tensor(j["ss_ext_wholesale_cost"].astype("float64").to_cupy()),
        torch.as_tensor(j["ss_sales_price"].astype("float64").to_cupy()),
        torch.as_tensor(j["ss_net_profit"].astype("float64").to_cupy()),
        torch.as_tensor(cd_marital_codes.to_cupy()),
        torch.as_tensor(cd_edu_codes.to_cupy()),
        torch.as_tensor(j["hd_dep_count"].astype("int32").to_cupy()),
        torch.as_tensor(ca_state_codes.to_cupy()),
        marital_map["M"], marital_map["S"], marital_map["W"],
        edu_map["Advanced Degree"], edu_map["College"], edu_map["2 yr Degree"],
        state_map["TX"], state_map["OH"], state_map["OR"], state_map["NM"],
        state_map["KY"], state_map["VA"], state_map["MS"],
    )

    return cudf.DataFrame({
        "avg1": [float(avg1_t.item())],
        "avg2": [float(avg2_t.item())],
        "avg3": [float(avg3_t.item())],
        "sum(ss_ext_wholesale_cost)": [float(sum_ewc_t.item())],
    })
