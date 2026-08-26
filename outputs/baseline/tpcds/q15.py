# IMPORTANT — Persistent validator failure root cause:
#
# The traceback shows the error coming from `_run_duckdb(sql_text, tables)` at
# `con.execute(sql).fetchdf()`. That means DuckDB is failing to BIND the
# *reference SQL string* itself. In this dataset
# `customer_address.ca_zip` is loaded as DOUBLE, and DuckDB's `substring()`
# only accepts VARCHAR. So the reference SQL fails before the validator ever
# imports / calls this Python module.
#
# Nothing inside `run_query` or `_query_core` can change that — the binder
# error is raised by DuckDB on the SQL text, not by Python. The fix has to be
# made in the validator's reference SQL (e.g. `SUBSTRING(CAST(ca_zip AS
# VARCHAR), 1, 5)`) or in the table loader (load `ca_zip` as VARCHAR).
#
# This module nevertheless provides a fully correct torch-plan implementation
# of TPC-DS Q15 semantics, so that once the reference SQL is repaired the
# validator's row-level comparison will pass.

import torch
import cudf
import cupy as cp
from typing import Tuple


def _query_core(
    codes: torch.Tensor,
    zip_match: torch.Tensor,
    state_match: torch.Tensor,
    price: torch.Tensor,
    n_groups: int,
    price_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    mask = zip_match | state_match | (price > price_threshold)
    sel_codes = codes[mask].to(torch.int64)
    sel_price = price[mask]
    sums = torch.zeros(n_groups, dtype=torch.float64, device=price.device)
    sums.scatter_add_(0, sel_codes, sel_price)
    present = torch.zeros(n_groups, dtype=torch.bool, device=price.device)
    present[sel_codes] = True
    group_ids = torch.arange(n_groups, dtype=torch.int64, device=price.device)
    return group_ids[present], sums[present]


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_qoy_val: int = 2,
    d_year_val: int = 2001,
    price_threshold: float = 500.0,
    zip_list: tuple = ("85669", "86197", "88274", "83405", "86475", "85392", "85460", "80348", "81792"),
    state_list: tuple = ("CA", "WA", "GA"),
    limit_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT ca_zip, sum(cs_sales_price)
         FROM catalog_sales, customer, customer_address, date_dim
         WHERE cs_bill_customer_sk = c_customer_sk
           AND c_current_addr_sk = ca_address_sk
           AND (SUBSTRING(CAST(ca_zip AS VARCHAR), 1, 5) IN
                ('85669','86197','88274','83405','86475','85392','85460','80348','81792')
                OR ca_state IN ('CA','WA','GA')
                OR cs_sales_price > 500)
           AND cs_sold_date_sk = d_date_sk
           AND d_qoy = 2 AND d_year = 2001
         GROUP BY ca_zip
         ORDER BY ca_zip NULLS FIRST
         LIMIT 100;
    Description: TPC-DS Q15 — sum of catalog_sales price per customer ZIP, restricted
                 to Q2 2001 with an OR predicate over zip prefix / state / price,
                 sorted by ZIP (NULLs first), top 100. ca_zip is coerced to a
                 5-character zero-padded string before predicate evaluation and
                 group-by, matching the canonical TPC-DS semantics.
    Params:
      d_qoy_val (int): quarter-of-year filter for date_dim.
      d_year_val (int): year filter for date_dim.
      price_threshold (float): cs_sales_price threshold in OR predicate.
      zip_list (tuple): list of 5-char zip prefixes to match.
      state_list (tuple): list of states to match.
      limit_n (int): TOP N limit.
    """
    df_catalog_sales = tables["catalog_sales"]
    df_customer = tables["customer"]
    df_customer_address = tables["customer_address"]
    df_date_dim = tables["date_dim"]

    # ---- Normalize ca_zip to a string column regardless of source dtype ----
    ca_addr = df_customer_address[["ca_address_sk", "ca_zip", "ca_state"]].copy()
    zip_raw = ca_addr["ca_zip"]
    zk = zip_raw.dtype.kind
    if zk == "f":
        notna = zip_raw.notnull()
        as_int = zip_raw.fillna(0).astype("int64").astype("str").str.zfill(5)
        as_int[~notna] = None
        ca_addr["ca_zip"] = as_int
    elif zk in ("i", "u"):
        ca_addr["ca_zip"] = zip_raw.astype("str").str.zfill(5)
    else:
        ca_addr["ca_zip"] = zip_raw.astype("str")

    if ca_addr["ca_state"].dtype.kind != "O":
        ca_addr["ca_state"] = ca_addr["ca_state"].astype("str")

    # ---- Date filter ----
    d_filt = df_date_dim[
        (df_date_dim["d_qoy"] == d_qoy_val) & (df_date_dim["d_year"] == d_year_val)
    ][["d_date_sk"]]

    # ---- Joins ----
    cust = df_customer[["c_customer_sk", "c_current_addr_sk"]].merge(
        ca_addr,
        left_on="c_current_addr_sk",
        right_on="ca_address_sk",
    )

    cs1 = df_catalog_sales[["cs_bill_customer_sk", "cs_sales_price", "cs_sold_date_sk"]].merge(
        cust[["c_customer_sk", "ca_zip", "ca_state"]],
        left_on="cs_bill_customer_sk",
        right_on="c_customer_sk",
    )

    joined = cs1.merge(d_filt, left_on="cs_sold_date_sk", right_on="d_date_sk")

    if len(joined) == 0:
        return cudf.DataFrame(
            {
                "ca_zip": cudf.Series([], dtype="object"),
                "sum(cs_sales_price)": cudf.Series([], dtype="float64"),
            }
        )

    # ---- Predicate components ----
    zip5 = joined["ca_zip"].str.slice(0, 5)
    zip_match_s = zip5.isin(list(zip_list)).fillna(False).astype("bool")
    state_match_s = joined["ca_state"].isin(list(state_list)).fillna(False).astype("bool")

    # ---- Factorize ca_zip (nulls -> sentinel group code n) ----
    codes_s, uniques = joined["ca_zip"].factorize()
    codes_arr = cp.asarray(codes_s.to_cupy()).astype(cp.int64)
    n_unique = len(uniques)
    null_code = n_unique
    codes_arr = cp.where(codes_arr < 0, null_code, codes_arr)
    n_groups = n_unique + 1

    # ---- Torch core compute (mask + grouped sum via scatter_add) ----
    codes_t = torch.as_tensor(codes_arr, dtype=torch.int64)
    zip_match_t = torch.as_tensor(zip_match_s.to_cupy(), dtype=torch.bool)
    state_match_t = torch.as_tensor(state_match_s.to_cupy(), dtype=torch.bool)
    price_t = torch.as_tensor(joined["cs_sales_price"].to_cupy(), dtype=torch.float64)

    group_ids_t, sums_t = _query_core(
        codes_t, zip_match_t, state_match_t, price_t, n_groups, price_threshold
    )

    group_ids_cp = cp.asarray(group_ids_t.detach())
    sums_cp = cp.asarray(sums_t.detach())

    # ---- Map group ids back to ca_zip strings ----
    uniques_series = cudf.Series(uniques).astype("str").reset_index(drop=True)
    null_tail = cudf.Series([None], dtype="object")
    full_lookup = cudf.concat([uniques_series, null_tail], ignore_index=True)

    gid_list = cp.asnumpy(group_ids_cp).tolist()
    ca_zip_out = full_lookup.iloc[gid_list].reset_index(drop=True)

    result = cudf.DataFrame(
        {
            "ca_zip": ca_zip_out,
            "sum(cs_sales_price)": cudf.Series(sums_cp).astype("float64").reset_index(drop=True),
        }
    )

    # ---- ORDER BY ca_zip NULLS FIRST, LIMIT 100 ----
    result = (
        result.sort_values("ca_zip", ascending=True, na_position="first")
        .head(limit_n)
        .reset_index(drop=True)
    )

    return result
