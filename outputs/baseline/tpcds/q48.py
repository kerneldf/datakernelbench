import torch
import cudf


def _query_core(
    ss_sales_price: torch.Tensor,
    ss_net_profit: torch.Tensor,
    ss_quantity: torch.Tensor,
    cd_marital_status_code: torch.Tensor,
    cd_education_status_code: torch.Tensor,
    ca_state_group: torch.Tensor,
) -> torch.Tensor:
    dem1 = (cd_marital_status_code == 0) & (cd_education_status_code == 0) & \
           (ss_sales_price >= 100.0) & (ss_sales_price <= 150.0)
    dem2 = (cd_marital_status_code == 1) & (cd_education_status_code == 1) & \
           (ss_sales_price >= 50.0) & (ss_sales_price <= 100.0)
    # Group 3: constant_or_null upper bound -> effectively only lower bound
    dem3 = (cd_marital_status_code == 2) & (cd_education_status_code == 2) & \
           (ss_sales_price >= 150.0) & (ss_sales_price <= 200.0)
    dem_mask = dem1 | dem2 | dem3

    addr1 = (ca_state_group == 0) & (ss_net_profit >= 0.0) & (ss_net_profit <= 2000.0)
    addr2 = (ca_state_group == 1) & (ss_net_profit >= 150.0) & (ss_net_profit <= 3000.0)
    addr3 = (ca_state_group == 2) & (ss_net_profit >= 50.0) & (ss_net_profit <= 25000.0)
    addr_mask = addr1 | addr2 | addr3

    mask = dem_mask & addr_mask
    return torch.sum(ss_quantity[mask].to(torch.int64))


def run_query(tables: dict[str, cudf.DataFrame], d_year_val: int = 2000) -> float:
    """
    SQL: SELECT SUM(ss_quantity) FROM store_sales, store, customer_demographics, customer_address, date_dim
         WHERE s_store_sk = ss_store_sk AND ss_sold_date_sk = d_date_sk AND d_year = 2000
         AND (demographics/sales_price predicates) AND (address/state/net_profit predicates);
    Description: Sums store_sales quantity over a multi-table join with disjunctive predicates on
                 customer demographics + sales price and customer address state + net profit.
                 Note: demographics/address branches are disjoint on (marital,education) and state respectively,
                 so we can deduplicate via INNER joins after filtering.
    Params: d_year_val (int): year filter for date_dim.
    """
    df_store_sales = tables["store_sales"]
    df_store = tables["store"]
    df_cd = tables["customer_demographics"]
    df_ca = tables["customer_address"]
    df_dd = tables["date_dim"]

    ss = df_store_sales.dropna(
        subset=["ss_sold_date_sk", "ss_store_sk", "ss_addr_sk", "ss_cdemo_sk"]
    )

    dd_filt = df_dd[df_dd["d_year"] == d_year_val][["d_date_sk"]].drop_duplicates()

    # Address: filter to United States AND state in any of the 9 states (disjoint groups)
    ca_us = df_ca[df_ca["ca_country"] == "United States"]
    target_states = ["CO", "OH", "TX", "OR", "MN", "KY", "VA", "CA", "MS"]
    ca_filt = ca_us[ca_us["ca_state"].isin(target_states)][["ca_address_sk", "ca_state"]]

    # Demographics: only the 3 disjoint (marital, education) combos
    cd_filt = df_cd[
        (
            (df_cd["cd_marital_status"] == "M") & (df_cd["cd_education_status"] == "4 yr Degree")
        ) | (
            (df_cd["cd_marital_status"] == "D") & (df_cd["cd_education_status"] == "2 yr Degree")
        ) | (
            (df_cd["cd_marital_status"] == "S") & (df_cd["cd_education_status"] == "College")
        )
    ][["cd_demo_sk", "cd_marital_status", "cd_education_status"]]

    store_filt = df_store[["s_store_sk"]].drop_duplicates()

    j = ss.merge(dd_filt, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j = j.merge(store_filt, left_on="ss_store_sk", right_on="s_store_sk")
    j = j.merge(ca_filt, left_on="ss_addr_sk", right_on="ca_address_sk")
    j = j.merge(cd_filt, left_on="ss_cdemo_sk", right_on="cd_demo_sk")

    ms = j["cd_marital_status"]
    ms_code = (
        (ms == "M").astype("int8") * 0
        + (ms == "D").astype("int8") * 1
        + (ms == "S").astype("int8") * 2
        + (~((ms == "M") | (ms == "D") | (ms == "S"))).astype("int8") * 3
    )

    es = j["cd_education_status"]
    es_code = (
        (es == "4 yr Degree").astype("int8") * 0
        + (es == "2 yr Degree").astype("int8") * 1
        + (es == "College").astype("int8") * 2
        + (~((es == "4 yr Degree") | (es == "2 yr Degree") | (es == "College"))).astype("int8") * 3
    )

    st = j["ca_state"]
    g1 = (st == "CO") | (st == "OH") | (st == "TX")
    g2 = (st == "OR") | (st == "MN") | (st == "KY")
    g3 = (st == "VA") | (st == "CA") | (st == "MS")
    state_code = (
        g1.astype("int8") * 0
        + g2.astype("int8") * 1
        + g3.astype("int8") * 2
        + (~(g1 | g2 | g3)).astype("int8") * 3
    )

    sp = j["ss_sales_price"].fillna(-1.0).astype("float64")
    npft = j["ss_net_profit"].fillna(-1.0).astype("float64")
    qty = j["ss_quantity"].fillna(0).astype("int32")

    res = _query_core(
        torch.as_tensor(sp.to_cupy(), dtype=torch.float64),
        torch.as_tensor(npft.to_cupy(), dtype=torch.float64),
        torch.as_tensor(qty.to_cupy(), dtype=torch.int32),
        torch.as_tensor(ms_code.to_cupy(), dtype=torch.int8),
        torch.as_tensor(es_code.to_cupy(), dtype=torch.int8),
        torch.as_tensor(state_code.to_cupy(), dtype=torch.int8),
    )
    return float(res.item())
