import torch
import cudf
import pandas as pd
import numpy as np
from typing import Tuple


def _query_core(
    cs_ship_date_sk: torch.Tensor,
    cs_sold_date_sk: torch.Tensor,
    group_id: torch.Tensor,
    num_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    diff = cs_ship_date_sk - cs_sold_date_sk
    b1 = (diff <= 30).to(torch.int64)
    b2 = ((diff > 30) & (diff <= 60)).to(torch.int64)
    b3 = ((diff > 60) & (diff <= 90)).to(torch.int64)
    b4 = ((diff > 90) & (diff <= 120)).to(torch.int64)
    b5 = (diff > 120).to(torch.int64)
    sum1 = torch.zeros(num_groups, dtype=torch.int64, device=b1.device).scatter_add_(0, group_id, b1)
    sum2 = torch.zeros(num_groups, dtype=torch.int64, device=b2.device).scatter_add_(0, group_id, b2)
    sum3 = torch.zeros(num_groups, dtype=torch.int64, device=b3.device).scatter_add_(0, group_id, b3)
    sum4 = torch.zeros(num_groups, dtype=torch.int64, device=b4.device).scatter_add_(0, group_id, b4)
    sum5 = torch.zeros(num_groups, dtype=torch.int64, device=b5.device).scatter_add_(0, group_id, b5)
    return sum1, sum2, sum3, sum4, sum5


def _to_pandas_safe(df: cudf.DataFrame, cols: list) -> pd.DataFrame:
    out = {}
    for c in cols:
        s = df[c]
        dt = str(s.dtype)
        if dt == "object" or dt == "string":
            out[c] = s.to_pandas()
        else:
            try:
                arr = s.to_cupy(na_value=np.nan if "float" in dt else 0).get()
            except Exception:
                arr = s.to_numpy()
            out[c] = pd.Series(arr)
    return pd.DataFrame(out)


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_month_seq_lo: int = 1200,
    d_month_seq_hi: int = 1211,
    w_substr_len: int = 20,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT w_substr, sm_type, LOWER(cc_name) cc_name_lower,
            sum(CASE WHEN diff<=30 THEN 1 ELSE 0 END) AS "30 days",
            sum(CASE WHEN diff>30 AND diff<=60 THEN 1 ELSE 0 END) AS "31-60 days",
            sum(CASE WHEN diff>60 AND diff<=90 THEN 1 ELSE 0 END) AS "61-90 days",
            sum(CASE WHEN diff>90 AND diff<=120 THEN 1 ELSE 0 END) AS "91-120 days",
            sum(CASE WHEN diff>120 THEN 1 ELSE 0 END) AS ">120 days"
        FROM catalog_sales JOIN warehouse JOIN ship_mode JOIN call_center JOIN date_dim
        WHERE d_month_seq BETWEEN 1200 AND 1211 AND join keys match
        GROUP BY w_substr, sm_type, cc_name
        ORDER BY w_substr, sm_type, cc_name_lower LIMIT 100;
    Description: Bucket catalog_sales shipping delays into 5 ranges.
    Params:
        d_month_seq_lo (int): inclusive lower bound for d_month_seq.
        d_month_seq_hi (int): inclusive upper bound for d_month_seq.
        w_substr_len (int): length of substring for w_warehouse_name.
        top_n (int): LIMIT for the final result.
    """
    df_catalog_sales = tables["catalog_sales"]
    df_warehouse = tables["warehouse"]
    df_ship_mode = tables["ship_mode"]
    df_call_center = tables["call_center"]
    df_date_dim = tables["date_dim"]

    wh_pdf = _to_pandas_safe(df_warehouse, ["w_warehouse_sk", "w_warehouse_name"])
    wh_pdf = wh_pdf.dropna(subset=["w_warehouse_sk"]).copy()
    wh_pdf["w_warehouse_sk"] = wh_pdf["w_warehouse_sk"].astype("int64")
    wh_pdf["w_substr"] = wh_pdf["w_warehouse_name"].astype("object").str.slice(0, w_substr_len)
    wh_pdf = wh_pdf[["w_warehouse_sk", "w_substr"]]

    sm_pdf = _to_pandas_safe(df_ship_mode, ["sm_ship_mode_sk", "sm_type"])
    sm_pdf = sm_pdf.dropna(subset=["sm_ship_mode_sk"]).copy()
    sm_pdf["sm_ship_mode_sk"] = sm_pdf["sm_ship_mode_sk"].astype("int64")

    cc_pdf = _to_pandas_safe(df_call_center, ["cc_call_center_sk", "cc_name"])
    cc_pdf = cc_pdf.dropna(subset=["cc_call_center_sk"]).copy()
    cc_pdf["cc_call_center_sk"] = cc_pdf["cc_call_center_sk"].astype("int64")
    cc_pdf["cc_name_lower"] = cc_pdf["cc_name"].astype("object").str.lower()
    cc_pdf = cc_pdf[["cc_call_center_sk", "cc_name_lower"]]

    dd = df_date_dim[["d_date_sk", "d_month_seq"]]
    dd = dd[
        dd["d_month_seq"].notnull()
        & dd["d_date_sk"].notnull()
        & (dd["d_month_seq"] >= d_month_seq_lo)
        & (dd["d_month_seq"] <= d_month_seq_hi)
    ][["d_date_sk"]]
    dd_pdf = _to_pandas_safe(dd, ["d_date_sk"])
    dd_pdf["d_date_sk"] = dd_pdf["d_date_sk"].astype("int64")

    cs_cols = [
        "cs_ship_date_sk",
        "cs_warehouse_sk",
        "cs_ship_mode_sk",
        "cs_call_center_sk",
        "cs_sold_date_sk",
    ]
    cs = df_catalog_sales[cs_cols]
    cs = cs.dropna(subset=cs_cols)
    cs_pdf = _to_pandas_safe(cs, cs_cols)
    for c in cs_cols:
        cs_pdf[c] = cs_pdf[c].astype("int64")

    j = cs_pdf.merge(dd_pdf, left_on="cs_ship_date_sk", right_on="d_date_sk")
    j = j.merge(sm_pdf, left_on="cs_ship_mode_sk", right_on="sm_ship_mode_sk")
    j = j.merge(wh_pdf, left_on="cs_warehouse_sk", right_on="w_warehouse_sk")
    j = j.merge(cc_pdf, left_on="cs_call_center_sk", right_on="cc_call_center_sk")

    if len(j) == 0:
        return cudf.DataFrame(
            {
                "w_substr": cudf.Series([], dtype="object"),
                "sm_type": cudf.Series([], dtype="object"),
                "cc_name_lower": cudf.Series([], dtype="object"),
                "30 days": cudf.Series([], dtype="int64"),
                "31-60 days": cudf.Series([], dtype="int64"),
                "61-90 days": cudf.Series([], dtype="int64"),
                "91-120 days": cudf.Series([], dtype="int64"),
                ">120 days": cudf.Series([], dtype="int64"),
            }
        )

    keys_pdf = j[["w_substr", "sm_type", "cc_name_lower"]]
    distinct_pdf = (
        keys_pdf.drop_duplicates()
        .sort_values(["w_substr", "sm_type", "cc_name_lower"], na_position="first")
        .reset_index(drop=True)
    )
    distinct_pdf["__gid"] = np.arange(len(distinct_pdf), dtype=np.int64)

    merged = keys_pdf.merge(
        distinct_pdf, on=["w_substr", "sm_type", "cc_name_lower"], how="left"
    )

    gid_np = merged["__gid"].to_numpy().astype(np.int64)
    ship_np = j["cs_ship_date_sk"].to_numpy().astype(np.int64)
    sold_np = j["cs_sold_date_sk"].to_numpy().astype(np.int64)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    group_id_t = torch.as_tensor(gid_np, dtype=torch.int64, device=device)
    cs_ship_t = torch.as_tensor(ship_np, dtype=torch.int64, device=device)
    cs_sold_t = torch.as_tensor(sold_np, dtype=torch.int64, device=device)

    num_groups = len(distinct_pdf)
    s1, s2, s3, s4, s5 = _query_core(cs_ship_t, cs_sold_t, group_id_t, num_groups)

    out_pdf = distinct_pdf[["w_substr", "sm_type", "cc_name_lower"]].copy()
    out_pdf["30 days"] = s1.detach().cpu().numpy()
    out_pdf["31-60 days"] = s2.detach().cpu().numpy()
    out_pdf["61-90 days"] = s3.detach().cpu().numpy()
    out_pdf["91-120 days"] = s4.detach().cpu().numpy()
    out_pdf[">120 days"] = s5.detach().cpu().numpy()

    out_pdf = (
        out_pdf.sort_values(
            ["w_substr", "sm_type", "cc_name_lower"], na_position="first"
        )
        .head(top_n)
        .reset_index(drop=True)
    )

    for c in ["w_substr", "sm_type", "cc_name_lower"]:
        col = out_pdf[c]
        out_pdf[c] = col.astype(object).where(col.notna(), None)

    return cudf.DataFrame.from_pandas(out_pdf)
