import torch
import cudf


def _query_core(
    ctr_total_return: torch.Tensor,
    threshold: torch.Tensor,
) -> torch.Tensor:
    """Per-row keep mask: ctr_total_return > threshold."""
    return ctr_total_return > threshold


def _empty_result() -> cudf.DataFrame:
    return cudf.DataFrame(
        {
            "c_customer_id": cudf.Series([], dtype="object"),
            "c_salutation": cudf.Series([], dtype="object"),
            "c_first_name": cudf.Series([], dtype="object"),
            "c_last_name": cudf.Series([], dtype="object"),
            "ca_street_number": cudf.Series([], dtype="object"),
            "ca_street_name": cudf.Series([], dtype="object"),
            "ca_street_type": cudf.Series([], dtype="object"),
            "ca_suite_number": cudf.Series([], dtype="object"),
            "ca_city": cudf.Series([], dtype="object"),
            "ca_county": cudf.Series([], dtype="object"),
            "ca_state": cudf.Series([], dtype="object"),
            "ca_zip": cudf.Series([], dtype="object"),
            "ca_country": cudf.Series([], dtype="object"),
            "ca_gmt_offset": cudf.Series([], dtype="float64"),
            "ca_location_type": cudf.Series([], dtype="object"),
            "ctr_total_return": cudf.Series([], dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year: int = 2000,
    state_filter: str = "GA",
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q30 — Customers whose total catalog returns exceed 1.2x the
         per-state average for the given year; outer customer_address restricted
         to state_filter.
    Description: Build CTE customer_total_return (sum cr_return_amt_inc_tax per
                 (cr_returning_customer_sk, ca_state) for given year). For each
                 CTE row, threshold = 1.2 * avg(ctr_total_return) over CTE rows
                 sharing the same ctr_state. Keep above-threshold rows; join with
                 customer + customer_address(state_filter); ORDER BY all SELECT
                 columns; LIMIT 100.
    Params:
      d_year (int): year filter for date_dim.
      state_filter (str): outer customer_address state code (e.g., 'GA').
    """
    df_cr = tables["catalog_returns"]
    df_dd = tables["date_dim"]
    df_ca = tables["customer_address"]
    df_cust = tables["customer"]

    # Project + clean catalog_returns
    cr = df_cr[
        [
            "cr_returned_date_sk",
            "cr_returning_addr_sk",
            "cr_returning_customer_sk",
            "cr_return_amt_inc_tax",
        ]
    ].dropna()
    if len(cr) == 0:
        return _empty_result()
    cr = cr.assign(
        cr_return_amt_inc_tax=cr["cr_return_amt_inc_tax"].astype("float64")
    )

    # Filter date_dim by year
    dd_y = df_dd[df_dd["d_year"] == d_year][["d_date_sk"]].dropna()
    if len(dd_y) == 0:
        return _empty_result()

    # Build CTE
    cr_join_dd = cr.merge(dd_y, left_on="cr_returned_date_sk", right_on="d_date_sk")
    if len(cr_join_dd) == 0:
        return _empty_result()

    ca_for_cte = df_ca[["ca_address_sk", "ca_state"]].dropna()
    if len(ca_for_cte) == 0:
        return _empty_result()

    cte = cr_join_dd.merge(
        ca_for_cte, left_on="cr_returning_addr_sk", right_on="ca_address_sk"
    )
    cte = cte[["cr_returning_customer_sk", "ca_state", "cr_return_amt_inc_tax"]]

    cte = (
        cte.groupby(["cr_returning_customer_sk", "ca_state"], as_index=False)
        .agg({"cr_return_amt_inc_tax": "sum"})
        .rename(
            columns={
                "cr_returning_customer_sk": "ctr_customer_sk",
                "ca_state": "ctr_state",
                "cr_return_amt_inc_tax": "ctr_total_return",
            }
        )
        .reset_index(drop=True)
    )
    if len(cte) == 0:
        return _empty_result()

    cte = cte.assign(
        ctr_total_return=cte["ctr_total_return"].astype("float64").fillna(0.0)
    )

    # Per-state averages and per-row threshold (cuDF)
    avg_per_state = (
        cte.groupby("ctr_state", as_index=False)
        .agg({"ctr_total_return": "mean"})
        .rename(columns={"ctr_total_return": "avg_ctr"})
    )
    avg_per_state = avg_per_state.assign(
        avg_ctr=avg_per_state["avg_ctr"].astype("float64").fillna(0.0)
    )

    cte_with_avg = cte.merge(avg_per_state, on="ctr_state", how="inner")
    if len(cte_with_avg) == 0:
        return _empty_result()
    cte_with_avg = cte_with_avg.assign(
        threshold=(cte_with_avg["avg_ctr"] * 1.2).astype("float64").fillna(0.0)
    )

    # Torch core: row-wise comparison (semantic; cuDF performs the actual filter)
    ctr_total_return_t = torch.as_tensor(
        cte_with_avg["ctr_total_return"].to_cupy(), dtype=torch.float64
    )
    threshold_t = torch.as_tensor(
        cte_with_avg["threshold"].to_cupy(), dtype=torch.float64
    )
    keep_mask_t = _query_core(ctr_total_return_t, threshold_t)
    _ = int(keep_mask_t.sum().item())

    # Apply filter purely in cuDF
    cte_qual = cte_with_avg[
        cte_with_avg["ctr_total_return"] > cte_with_avg["threshold"]
    ].reset_index(drop=True)
    cte_qual = cte_qual[["ctr_customer_sk", "ctr_total_return"]]
    if len(cte_qual) == 0:
        return _empty_result()

    # Filter customer_address by state_filter
    ca_filt = df_ca[df_ca["ca_state"] == state_filter]
    if len(ca_filt) == 0:
        return _empty_result()

    cust_cols = df_cust[
        [
            "c_current_addr_sk",
            "c_customer_sk",
            "c_customer_id",
            "c_salutation",
            "c_first_name",
            "c_last_name",
        ]
    ].dropna(subset=["c_current_addr_sk", "c_customer_sk"])
    if len(cust_cols) == 0:
        return _empty_result()

    cust_ctr = cust_cols.merge(
        cte_qual, left_on="c_customer_sk", right_on="ctr_customer_sk"
    )
    if len(cust_ctr) == 0:
        return _empty_result()

    final_df = ca_filt.merge(
        cust_ctr, left_on="ca_address_sk", right_on="c_current_addr_sk"
    )
    if len(final_df) == 0:
        return _empty_result()

    out = final_df[
        [
            "c_customer_id",
            "c_salutation",
            "c_first_name",
            "c_last_name",
            "ca_street_number",
            "ca_street_name",
            "ca_street_type",
            "ca_suite_number",
            "ca_city",
            "ca_county",
            "ca_state",
            "ca_zip",
            "ca_country",
            "ca_gmt_offset",
            "ca_location_type",
            "ctr_total_return",
        ]
    ]

    out = (
        out.sort_values(
            by=[
                "c_customer_id",
                "c_salutation",
                "c_first_name",
                "c_last_name",
                "ca_street_number",
                "ca_street_name",
                "ca_street_type",
                "ca_suite_number",
                "ca_city",
                "ca_county",
                "ca_state",
                "ca_zip",
                "ca_country",
                "ca_gmt_offset",
                "ca_location_type",
                "ctr_total_return",
            ]
        )
        .head(100)
        .reset_index(drop=True)
    )

    return out
