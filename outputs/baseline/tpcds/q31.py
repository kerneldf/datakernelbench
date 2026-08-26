import torch
import cudf


def _query_core(
    ss_county_id: torch.Tensor,
    ss_qoy: torch.Tensor,
    ss_store_sales: torch.Tensor,
    ws_county_id: torch.Tensor,
    ws_qoy: torch.Tensor,
    ws_web_sales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Build per-(county, quarter) aligned arrays.
    all_counties = torch.cat([ss_county_id, ws_county_id])
    unique_counties = torch.unique(all_counties, sorted=True)
    n = unique_counties.numel()

    device = ss_store_sales.device
    ss_q = torch.full((n, 4), float("nan"), dtype=torch.float64, device=device)
    ws_q = torch.full((n, 4), float("nan"), dtype=torch.float64, device=device)

    ss_idx = torch.searchsorted(unique_counties, ss_county_id)
    ws_idx = torch.searchsorted(unique_counties, ws_county_id)

    ss_q[ss_idx, ss_qoy.to(torch.int64)] = ss_store_sales
    ws_q[ws_idx, ws_qoy.to(torch.int64)] = ws_web_sales

    ss1 = ss_q[:, 1]
    ss2 = ss_q[:, 2]
    ss3 = ss_q[:, 3]
    ws1 = ws_q[:, 1]
    ws2 = ws_q[:, 2]
    ws3 = ws_q[:, 3]

    def safe_ratio(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        out = torch.full_like(num, float("nan"))
        mask = den > 0.0
        out[mask] = num[mask] / den[mask]
        return out

    web_q1_q2 = safe_ratio(ws2, ws1)
    store_q1_q2 = safe_ratio(ss2, ss1)
    web_q2_q3 = safe_ratio(ws3, ws2)
    store_q2_q3 = safe_ratio(ss3, ss2)

    present = (
        ~torch.isnan(ss1) & ~torch.isnan(ss2) & ~torch.isnan(ss3)
        & ~torch.isnan(ws1) & ~torch.isnan(ws2) & ~torch.isnan(ws3)
    )
    cond1 = web_q1_q2 > store_q1_q2
    cond2 = web_q2_q3 > store_q2_q3
    final_mask = present & cond1 & cond2

    keep_idx = torch.nonzero(final_mask, as_tuple=False).flatten()
    counties_out = unique_counties[keep_idx]
    return (
        counties_out,
        web_q1_q2[keep_idx],
        store_q1_q2[keep_idx],
        web_q2_q3[keep_idx],
        store_q2_q3[keep_idx],
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    target_year: int = 2000,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q31 - Compares quarter-over-quarter web vs store sales increases by county for a given year.
    Description:
        Builds two CTEs (store and web) summing extended sales price grouped by county/qoy/year,
        then for year=2000 finds counties where the web sales growth ratio Q1->Q2 and Q2->Q3
        exceeds the corresponding store sales growth ratio. Output is ordered by ca_county.
    Params:
        target_year (int): the year filter (default 2000).
    """
    df_store_sales = tables["store_sales"]
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]
    df_customer_address = tables["customer_address"]

    dd = df_date_dim[
        (df_date_dim["d_year"] == target_year)
        & (df_date_dim["d_qoy"].isin([1, 2, 3]))
    ][["d_date_sk", "d_qoy"]]

    ca = df_customer_address[["ca_address_sk", "ca_county"]]

    # ---- Store sales aggregation ----
    ss = df_store_sales[["ss_sold_date_sk", "ss_addr_sk", "ss_ext_sales_price"]]
    ss = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    ss = ss.merge(ca, left_on="ss_addr_sk", right_on="ca_address_sk")
    ss_grouped = (
        ss.groupby(["ca_county", "d_qoy"], as_index=False)["ss_ext_sales_price"]
        .sum()
        .rename(columns={"ss_ext_sales_price": "store_sales"})
    )

    # ---- Web sales aggregation ----
    ws = df_web_sales[["ws_sold_date_sk", "ws_bill_addr_sk", "ws_ext_sales_price"]]
    ws = ws.merge(dd, left_on="ws_sold_date_sk", right_on="d_date_sk")
    ws = ws.merge(ca, left_on="ws_bill_addr_sk", right_on="ca_address_sk")
    ws_grouped = (
        ws.groupby(["ca_county", "d_qoy"], as_index=False)["ws_ext_sales_price"]
        .sum()
        .rename(columns={"ws_ext_sales_price": "web_sales"})
    )

    # Build unified categorical for ca_county
    counties_union = cudf.concat(
        [ss_grouped["ca_county"], ws_grouped["ca_county"]], ignore_index=True
    )
    unique_counties_series = counties_union.dropna().unique().sort_values().reset_index(drop=True)
    cat_dtype = cudf.CategoricalDtype(categories=unique_counties_series, ordered=True)

    ss_county_codes = ss_grouped["ca_county"].astype(cat_dtype).cat.codes.astype("int64")
    ws_county_codes = ws_grouped["ca_county"].astype(cat_dtype).cat.codes.astype("int64")

    ss_county_t = torch.as_tensor(ss_county_codes.to_cupy(), dtype=torch.int64)
    ss_qoy_t = torch.as_tensor(ss_grouped["d_qoy"].astype("int64").to_cupy(), dtype=torch.int64)
    ss_sales_t = torch.as_tensor(ss_grouped["store_sales"].astype("float64").to_cupy(), dtype=torch.float64)

    ws_county_t = torch.as_tensor(ws_county_codes.to_cupy(), dtype=torch.int64)
    ws_qoy_t = torch.as_tensor(ws_grouped["d_qoy"].astype("int64").to_cupy(), dtype=torch.int64)
    ws_sales_t = torch.as_tensor(ws_grouped["web_sales"].astype("float64").to_cupy(), dtype=torch.float64)

    counties_out_t, web12_t, store12_t, web23_t, store23_t = _query_core(
        ss_county_t, ss_qoy_t, ss_sales_t,
        ws_county_t, ws_qoy_t, ws_sales_t,
    )

    # Decode county codes back to strings via categorical
    codes_series = cudf.Series(counties_out_t).astype("int32")
    # Build a categorical from codes + categories
    decoded = unique_counties_series.iloc[codes_series.to_pandas()].reset_index(drop=True)
    # Convert pandas Series back to cudf
    ca_county_out = cudf.Series(decoded)

    n_out = len(codes_series)
    d_year_col = cudf.Series([target_year] * n_out, dtype="int64")

    out = cudf.DataFrame({
        "ca_county": ca_county_out,
        "d_year": d_year_col,
        "web_q1_q2_increase": cudf.Series(web12_t),
        "store_q1_q2_increase": cudf.Series(store12_t),
        "web_q2_q3_increase": cudf.Series(web23_t),
        "store_q2_q3_increase": cudf.Series(store23_t),
    })

    out = out.sort_values("ca_county").reset_index(drop=True)
    return out
