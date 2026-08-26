import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    # CTE inputs (after CTE aggregation, joined to customer & customer_address GA)
    ctr_total_return: torch.Tensor,        # float64
    ctr_state_id: torch.Tensor,            # int32 - state encoded for the per-customer rows
    # State-level averages (one entry per unique state)
    state_unique_ids: torch.Tensor,        # int32
    state_avg_total: torch.Tensor,         # float64 (avg per state)
    multiplier: float,
) -> torch.Tensor:
    # For each row in ctr1, find avg per its state via searchsorted (state_unique_ids sorted)
    pos = torch.searchsorted(state_unique_ids, ctr_state_id)
    avg_for_row = state_avg_total[pos]
    threshold = avg_for_row * multiplier
    mask = ctr_total_return > threshold
    return mask


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_val: int = 2002,
    state_filter: str = "GA",
    multiplier: float = 1.2,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: WITH customer_total_return AS (SELECT wr_returning_customer_sk AS ctr_customer_sk,
            ca_state AS ctr_state, sum(wr_return_amt) AS ctr_total_return
            FROM web_returns, date_dim, customer_address
            WHERE wr_returned_date_sk = d_date_sk AND d_year = 2002
            AND wr_returning_addr_sk = ca_address_sk
            GROUP BY wr_returning_customer_sk, ca_state)
        SELECT c_customer_id, ..., ctr_total_return
        FROM customer_total_return ctr1, customer_address, customer
        WHERE ctr1.ctr_total_return > (SELECT avg(ctr_total_return)*1.2
            FROM customer_total_return ctr2 WHERE ctr1.ctr_state = ctr2.ctr_state)
        AND ca_address_sk = c_current_addr_sk AND ca_state = 'GA'
        AND ctr1.ctr_customer_sk = c_customer_sk
        ORDER BY ... LIMIT 100;
    Description: TPC-DS Q30 - Customers whose web returns exceed 1.2x state average, in GA.
    Params:
        d_year_val (int): Year filter for date_dim.
        state_filter (str): State filter for second customer_address join.
        multiplier (float): Threshold multiplier on state-avg total return.
        top_n (int): LIMIT.
    """
    df_web_returns = tables["web_returns"]
    df_date_dim = tables["date_dim"]
    df_customer_address = tables["customer_address"]
    df_customer = tables["customer"]

    # --- Build CTE: customer_total_return ---
    dd = df_date_dim[df_date_dim["d_year"] == d_year_val][["d_date_sk"]]
    wr = df_web_returns[[
        "wr_returned_date_sk",
        "wr_returning_addr_sk",
        "wr_returning_customer_sk",
        "wr_return_amt",
    ]]
    wr_dd = wr.merge(dd, left_on="wr_returned_date_sk", right_on="d_date_sk")
    ca_all = df_customer_address[["ca_address_sk", "ca_state"]]
    wr_dd_ca = wr_dd.merge(ca_all, left_on="wr_returning_addr_sk", right_on="ca_address_sk")

    ctr = (
        wr_dd_ca.groupby(["wr_returning_customer_sk", "ca_state"], as_index=False)
        .agg({"wr_return_amt": "sum"})
        .rename(columns={
            "wr_returning_customer_sk": "ctr_customer_sk",
            "ca_state": "ctr_state",
            "wr_return_amt": "ctr_total_return",
        })
    )

    # --- Customers in GA ---
    ca_ga = df_customer_address[df_customer_address["ca_state"] == state_filter][["ca_address_sk"]]
    cust = df_customer[[
        "c_current_addr_sk", "c_customer_sk", "c_customer_id", "c_salutation",
        "c_first_name", "c_last_name", "c_preferred_cust_flag",
        "c_birth_day", "c_birth_month", "c_birth_year", "c_birth_country",
        "c_login", "c_email_address", "c_last_review_date_sk",
    ]]
    cust_ga = cust.merge(ca_ga, left_on="c_current_addr_sk", right_on="ca_address_sk")

    # Join ctr with cust_ga on ctr_customer_sk = c_customer_sk
    joined = cust_ga.merge(ctr, left_on="c_customer_sk", right_on="ctr_customer_sk")

    if len(joined) == 0:
        return cudf.DataFrame({
            "c_customer_id": cudf.Series([], dtype="object"),
            "c_salutation": cudf.Series([], dtype="object"),
            "c_first_name": cudf.Series([], dtype="object"),
            "c_last_name": cudf.Series([], dtype="object"),
            "c_preferred_cust_flag": cudf.Series([], dtype="object"),
            "c_birth_day": cudf.Series([], dtype="int64"),
            "c_birth_month": cudf.Series([], dtype="int64"),
            "c_birth_year": cudf.Series([], dtype="int64"),
            "c_birth_country": cudf.Series([], dtype="object"),
            "c_login": cudf.Series([], dtype="object"),
            "c_email_address": cudf.Series([], dtype="object"),
            "c_last_review_date_sk": cudf.Series([], dtype="int64"),
            "ctr_total_return": cudf.Series([], dtype="float64"),
        })

    # Encode ctr_state to integer ids (using full ctr's set of states)
    # Build state -> id mapping from ctr (the one used for averages)
    ctr_state_codes = ctr["ctr_state"].astype("category")
    state_categories = ctr_state_codes.cat.categories  # cudf Index
    ctr["_state_id"] = ctr_state_codes.cat.codes.astype("int32")

    # Compute per-state average
    state_avg = ctr.groupby("_state_id", as_index=False).agg({"ctr_total_return": "mean"})
    state_avg = state_avg.sort_values("_state_id")

    # Map joined rows' ctr_state to same code space
    joined_state_codes = joined["ctr_state"].astype(state_categories.dtype)
    # Use categorical with same categories
    joined["_state_id"] = (
        cudf.Series(joined_state_codes)
        .astype(cudf.CategoricalDtype(categories=state_categories, ordered=False))
        .cat.codes.astype("int32")
    )

    # Tensors for compute core
    ctr_total_return_t = torch.as_tensor(joined["ctr_total_return"].to_cupy(), dtype=torch.float64)
    ctr_state_id_t = torch.as_tensor(joined["_state_id"].to_cupy(), dtype=torch.int32)
    state_unique_ids_t = torch.as_tensor(state_avg["_state_id"].to_cupy(), dtype=torch.int32)
    state_avg_total_t = torch.as_tensor(state_avg["ctr_total_return"].to_cupy(), dtype=torch.float64)

    mask_t = _query_core(
        ctr_total_return_t,
        ctr_state_id_t,
        state_unique_ids_t,
        state_avg_total_t,
        float(multiplier),
    )

    # Apply mask
    mask_series = cudf.Series(mask_t)
    filtered = joined[mask_series].reset_index(drop=True)

    # Select output columns
    out = filtered[[
        "c_customer_id", "c_salutation", "c_first_name", "c_last_name",
        "c_preferred_cust_flag", "c_birth_day", "c_birth_month", "c_birth_year",
        "c_birth_country", "c_login", "c_email_address", "c_last_review_date_sk",
        "ctr_total_return",
    ]]

    # Order by all columns ascending NULLS FIRST
    sort_cols = list(out.columns)
    out = out.sort_values(by=sort_cols, na_position="first").head(top_n).reset_index(drop=True)

    return out
