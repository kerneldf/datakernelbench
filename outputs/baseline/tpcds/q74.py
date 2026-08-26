import torch
import cudf


def _query_core(
    s_first: torch.Tensor,
    s_sec: torch.Tensor,
    w_first: torch.Tensor,
    w_sec: torch.Tensor,
) -> torch.Tensor:
    s_ratio = s_sec / s_first
    w_ratio = w_sec / w_first
    return w_ratio > s_ratio


def run_query(tables: dict[str, cudf.DataFrame], year: int = 2001) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q4 - 4-way self-join over year_total CTE comparing
         (web_sec/web_first) > (store_sec/store_first) ratios across two years.
    Description: Customer ratio comparison across store/web channels for two years.
    Params: year (int): first year (second year is year + 1).
    """
    df_customer = tables["customer"]
    df_store_sales = tables["store_sales"]
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]

    year2 = year + 1

    dd = df_date_dim[
        (df_date_dim["d_year"] == year) | (df_date_dim["d_year"] == year2)
    ][["d_date_sk", "d_year"]]

    cust = df_customer[
        ["c_customer_sk", "c_customer_id", "c_first_name", "c_last_name"]
    ]

    # ---- Store sales aggregate ----
    ss_src = df_store_sales[["ss_customer_sk", "ss_sold_date_sk", "ss_net_paid"]].copy()
    ss_src["ss_net_paid"] = ss_src["ss_net_paid"].astype("float64")
    ss = ss_src.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss = ss.merge(cust, left_on="ss_customer_sk", right_on="c_customer_sk")
    ss_agg = ss.groupby(
        ["c_customer_id", "c_first_name", "c_last_name", "d_year"],
        as_index=False,
        dropna=False,
    ).agg({"ss_net_paid": "sum"})

    s_first = ss_agg[ss_agg["d_year"] == year][
        ["c_customer_id", "c_first_name", "c_last_name", "ss_net_paid"]
    ].rename(columns={"ss_net_paid": "s_first_total"})
    s_first = s_first[s_first["s_first_total"] > 0].reset_index(drop=True)

    s_sec = ss_agg[ss_agg["d_year"] == year2][
        ["c_customer_id", "c_first_name", "c_last_name", "ss_net_paid"]
    ].rename(columns={"ss_net_paid": "s_sec_total"}).reset_index(drop=True)

    # ---- Web sales aggregate (group by name cols too, matching SQL CTE) ----
    ws_src = df_web_sales[["ws_bill_customer_sk", "ws_sold_date_sk", "ws_net_paid"]].copy()
    ws_src["ws_net_paid"] = ws_src["ws_net_paid"].astype("float64")
    ws = ws_src.merge(dd, left_on="ws_sold_date_sk", right_on="d_date_sk")
    ws = ws.merge(cust, left_on="ws_bill_customer_sk", right_on="c_customer_sk")
    ws_agg = ws.groupby(
        ["c_customer_id", "c_first_name", "c_last_name", "d_year"],
        as_index=False,
        dropna=False,
    ).agg({"ws_net_paid": "sum"})

    # For w_first/w_sec we only need customer_id + total (joins are on customer_id only)
    # But the SQL groupby includes names; since the join key is customer_id, multiple
    # name variations per customer would still collapse via DISTINCT customer_id.
    # We aggregate further by customer_id to avoid fan-out from differing names.
    w_first = ws_agg[ws_agg["d_year"] == year][
        ["c_customer_id", "ws_net_paid"]
    ].rename(columns={"ws_net_paid": "w_first_total"})
    w_first = w_first.groupby("c_customer_id", as_index=False, dropna=False).agg(
        {"w_first_total": "sum"}
    )
    w_first = w_first[w_first["w_first_total"] > 0].reset_index(drop=True)

    w_sec = ws_agg[ws_agg["d_year"] == year2][
        ["c_customer_id", "ws_net_paid"]
    ].rename(columns={"ws_net_paid": "w_sec_total"})
    w_sec = w_sec.groupby("c_customer_id", as_index=False, dropna=False).agg(
        {"w_sec_total": "sum"}
    ).reset_index(drop=True)

    # Same collapse for store first (only customer_id needed for join, total comes from this row)
    s_first_j = s_first[["c_customer_id", "s_first_total"]].groupby(
        "c_customer_id", as_index=False, dropna=False
    ).agg({"s_first_total": "sum"})

    # ---- 4-way self-join on customer_id ----
    # s_sec carries the output names (customer_first_name, customer_last_name from t_s_secyear)
    joined = (
        s_sec.merge(s_first_j, on="c_customer_id")
        .merge(w_first, on="c_customer_id")
        .merge(w_sec, on="c_customer_id")
        .reset_index(drop=True)
    )

    if len(joined) == 0:
        return cudf.DataFrame(
            {
                "customer_id": cudf.Series([], dtype="object"),
                "customer_first_name": cudf.Series([], dtype="object"),
                "customer_last_name": cudf.Series([], dtype="object"),
            }
        )

    s_first_t = torch.as_tensor(joined["s_first_total"].to_cupy(), dtype=torch.float64)
    s_sec_t = torch.as_tensor(joined["s_sec_total"].to_cupy(), dtype=torch.float64)
    w_first_t = torch.as_tensor(joined["w_first_total"].to_cupy(), dtype=torch.float64)
    w_sec_t = torch.as_tensor(joined["w_sec_total"].to_cupy(), dtype=torch.float64)

    mask_t = _query_core(s_first_t, s_sec_t, w_first_t, w_sec_t)

    mask_series = cudf.Series(mask_t.to(torch.bool))
    filtered = joined[mask_series]

    result = filtered[["c_customer_id", "c_first_name", "c_last_name"]].rename(
        columns={
            "c_customer_id": "customer_id",
            "c_first_name": "customer_first_name",
            "c_last_name": "customer_last_name",
        }
    )

    result = (
        result.sort_values("customer_id", na_position="first")
        .head(100)
        .reset_index(drop=True)
    )
    return result
