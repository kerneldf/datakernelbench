```python
import torch
import cudf
import pandas as pd
import numpy as np


def _query_core(
    reason_ids: torch.Tensor,
    ws_quantity: torch.Tensor,
    wr_refunded_cash: torch.Tensor,
    wr_fee: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    unique_ids, inverse = torch.unique(reason_ids, return_inverse=True)
    n = unique_ids.shape[0]
    dev = reason_ids.device
    counts = torch.zeros(n, dtype=torch.float64, device=dev)
    counts.scatter_add_(0, inverse, torch.ones_like(ws_quantity, dtype=torch.float64))
    sq = torch.zeros(n, dtype=torch.float64, device=dev)
    sq.scatter_add_(0, inverse, ws_quantity.to(torch.float64))
    sc = torch.zeros(n, dtype=torch.float64, device=dev)
    sc.scatter_add_(0, inverse, wr_refunded_cash.to(torch.float64))
    sf = torch.zeros(n, dtype=torch.float64, device=dev)
    sf.scatter_add_(0, inverse, wr_fee.to(torch.float64))
    return unique_ids, sq / counts, sc / counts, sf / counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    year_val: int = 2000,
    country_val: str = "United States",
    ms_m: str = "M",
    es_m: str = "Advanced Degree",
    sp_m_lo: float = 100.00,
    sp_m_hi: float = 150.00,
    ms_s: str = "S",
    es_s: str = "College",
    sp_s_lo: float = 50.00,
    sp_s_hi: float = 100.00,
    ms_w: str = "W",
    es_w: str = "2 yr Degree",
    sp_w_lo: float = 150.00,
    sp_w_hi: float = 200.00,
    states_a: tuple[str, ...] = ("IN", "OH", "NJ"),
    np_a_lo: float = 100.0,
    np_a_hi: float = 200.0,
    states_b: tuple[str, ...] = ("WI", "CT", "KY"),
    np_b_lo: float = 150.0,
    np_b_hi: float = 300.0,
    states_c: tuple[str, ...] = ("LA", "IA", "AR"),
    np_c_lo: float = 50.0,
    np_c_hi: float = 250.0,
    limit_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q85 - SELECT SUBSTRING(r_reason_desc,1,20), avg(ws_quantity), avg(wr_refunded_cash), avg(wr_fee) ... GROUP BY r_reason_desc ORDER BY ... LIMIT 100;
    Description: Web returns analysis grouped by reason desc with multiple OR-buckets.
    Params: filter literals and limit_n.
    """
    def _to_pd(name: str) -> pd.DataFrame:
        t = tables[name]
        if isinstance(t, cudf.DataFrame):
            return t.to_pandas()
        return t

    pdf_ws = _to_pd("web_sales")
    pdf_wr = _to_pd("web_returns")
    pdf_wp = _to_pd("web_page")
    pdf_cd = _to_pd("customer_demographics")
    pdf_ca = _to_pd("customer_address")
    pdf_dd = _to_pd("date_dim")
    pdf_r = _to_pd("reason")

    out_cols = [
        "substring(r_reason_desc, 1, 20)",
        "avg1",
        "avg2",
        "avg(wr_fee)",
    ]
    empty_pdf = pd.DataFrame(
        {
            out_cols[0]: pd.Series([], dtype="object"),
            out_cols[1]: pd.Series([], dtype="float64"),
            out_cols[2]: pd.Series([], dtype="float64"),
            out_cols[3]: pd.Series([], dtype="float64"),
        }
    )

    def _to_cudf(pdf: pd.DataFrame) -> cudf.DataFrame:
        return cudf.DataFrame.from_pandas(pdf)

    dd_f = pdf_dd.dropna(subset=["d_year"])
    dd_f = dd_f[dd_f["d_year"] == year_val][["d_date_sk"]]

    ws_cols = [
        "ws_web_page_sk", "ws_item_sk", "ws_order_number",
        "ws_sold_date_sk", "ws_sales_price", "ws_net_profit", "ws_quantity",
    ]
    ws_clean = pdf_ws[ws_cols].dropna(
        subset=["ws_sold_date_sk", "ws_item_sk", "ws_order_number", "ws_web_page_sk"]
    )
    ws_dd = ws_clean.merge(dd_f, left_on="ws_sold_date_sk", right_on="d_date_sk")

    wr_cols = [
        "wr_item_sk", "wr_order_number", "wr_refunded_cdemo_sk",
        "wr_returning_cdemo_sk", "wr_refunded_addr_sk", "wr_reason_sk",
        "wr_refunded_cash", "wr_fee",
    ]
    wr_clean = pdf_wr[wr_cols].dropna(
        subset=[
            "wr_item_sk", "wr_order_number", "wr_refunded_cdemo_sk",
            "wr_returning_cdemo_sk", "wr_refunded_addr_sk", "wr_reason_sk",
        ]
    )
    wr_ws = wr_clean.merge(
        ws_dd,
        left_on=["wr_item_sk", "wr_order_number"],
        right_on=["ws_item_sk", "ws_order_number"],
    )

    ca_clean = pdf_ca.dropna(subset=["ca_address_sk"])
    ca_f = ca_clean[ca_clean["ca_country"] == country_val][["ca_address_sk", "ca_state"]]
    j_ca = wr_ws.merge(ca_f, left_on="wr_refunded_addr_sk", right_on="ca_address_sk")
    if len(j_ca) == 0:
        return _to_cudf(empty_pdf)

    np_col = j_ca["ws_net_profit"]
    state_col = j_ca["ca_state"]
    cond_a = (np_col >= np_a_lo) & (np_col <= np_a_hi) & state_col.isin(list(states_a))
    cond_b = (np_col >= np_b_lo) & (np_col <= np_b_hi) & state_col.isin(list(states_b))
    cond_c = (np_col >= np_c_lo) & (np_col <= np_c_hi) & state_col.isin(list(states_c))
    mask_loc = (cond_a | cond_b | cond_c).fillna(False)
    j_ca = j_ca[mask_loc]
    if len(j_ca) == 0:
        return _to_cudf(empty_pdf)

    cd_clean = pdf_cd.dropna(subset=["cd_demo_sk"])
    cd1 = cd_clean.rename(
        columns={
            "cd_demo_sk": "cd1_demo_sk",
            "cd_marital_status": "cd1_marital_status",
            "cd_education_status": "cd1_education_status",
        }
    )[["cd1_demo_sk", "cd1_marital_status", "cd1_education_status"]]
    j_cd1 = j_ca.merge(cd1, left_on="wr_refunded_cdemo_sk", right_on="cd1_demo_sk")
    if len(j_cd1) == 0:
        return _to_cudf(empty_pdf)

    sp = j_cd1["ws_sales_price"]
    ms1 = j_cd1["cd1_marital_status"]
    es1 = j_cd1["cd1_education_status"]
    cond_m = (ms1 == ms_m) & (es1 == es_m) & (sp >= sp_m_lo) & (sp <= sp_m_hi)
    cond_s = (ms1 == ms_s) & (es1 == es_s) & (sp >= sp_s_lo) & (sp <= sp_s_hi)
    cond_w = (ms1 == ms_w) & (es1 == es_w) & (sp >= sp_w_lo) & (sp <= sp_w_hi)
    mask_demo = (cond_m | cond_s | cond_w).fillna(False)
    j_cd1 = j_cd1[mask_demo]
    if len(j_cd1) == 0:
        return _to_cudf(empty_pdf)

    cd2 = cd_clean.rename(
        columns={
            "cd_demo_sk": "cd2_demo_sk",
            "cd_marital_status": "cd2_marital_status",
            "cd_education_status": "cd2_education_status",
        }
    )[["cd2_demo_sk", "cd2_marital_status", "cd2_education_status"]]
    j_cd2 = j_cd1.merge(
        cd2,
        left_on=["wr_returning_cdemo_sk", "cd1_marital_status", "cd1_education_status"],
        right_on=["cd2_demo_sk", "cd2_marital_status", "cd2_education_status"],
    )
    if len(j_cd2) == 0:
        return _to_cudf(empty_pdf)

    r_clean = pdf_r.dropna(subset=["r_reason_sk"])
    j_r = j_cd2.merge(
        r_clean[["r_reason_sk", "r_reason_desc"]],
        left_on="wr_reason_sk", right_on="r_reason_sk",
    )

    wp_clean = pdf_wp.dropna(subset=["wp_web_page_sk"])
    j_wp = j_r.merge(
        wp_clean[["wp_web_page_sk"]],
        left_on="ws_web_page_sk", right_on="wp_web_page_sk",
    )
    if len(j_wp) == 0:
        return _to_cudf(empty_pdf)

    j_wp = j_wp.dropna(subset=["ws_quantity", "wr_refunded_cash", "wr_fee", "r_reason_desc"])
    if len(j_wp) == 0:
        return _to_cudf(empty_pdf)

    codes_arr, uniques_arr = pd.factorize(j_wp["r_reason_desc"].values)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reason_ids_t = torch.as_tensor(codes_arr.astype(np.int64), device=device)
    ws_quantity_t = torch.as_tensor(j_wp["ws_quantity"].to_numpy(dtype=np.float64), device=device)
    wr_cash_t = torch.as_tensor(j_wp["wr_refunded_cash"].to_numpy(dtype=np.float64), device=device)
    wr_fee_t = torch.as_tensor(j_wp["wr_fee"].to_numpy(dtype=np.float64), device=device)

    uids_t, avg1_t, avg2_t, avg3_t = _query_core(
        reason_ids_t, ws_quantity_t, wr_cash_t, wr_fee_t
    )

    uids_host = uids_t.cpu().numpy().tolist()
    uniques_list = list(uniques_arr)
    desc_list = [uniques_list[i] for i in uids_host]
    sub_list = [(s[:20] if isinstance(s, str) else None) for s in desc_list]

    pd
