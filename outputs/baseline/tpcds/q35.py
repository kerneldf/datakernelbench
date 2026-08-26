import torch
import cudf
import cupy


def _query_core(
    c_customer_sk: torch.Tensor,
    ss_customers_sorted: torch.Tensor,
    ws_customers_sorted: torch.Tensor,
    cs_customers_sorted: torch.Tensor,
) -> torch.Tensor:
    """Compute EXISTS-subquery mask for each customer key.
    Returns boolean mask = (in store_sales) AND (in web_sales OR in catalog_sales).
    """
    def isin_sorted(values: torch.Tensor, sorted_set: torch.Tensor) -> torch.Tensor:
        if sorted_set.numel() == 0:
            return torch.zeros_like(values, dtype=torch.bool)
        idx = torch.searchsorted(sorted_set, values)
        idx_clamped = torch.clamp(idx, max=sorted_set.numel() - 1)
        return sorted_set[idx_clamped] == values

    in_ss = isin_sorted(c_customer_sk, ss_customers_sorted)
    in_ws = isin_sorted(c_customer_sk, ws_customers_sorted)
    in_cs = isin_sorted(c_customer_sk, cs_customers_sorted)
    return in_ss & (in_ws | in_cs)


def _filter_sales_customers(
    df_sales: cudf.DataFrame,
    cust_col: str,
    date_col: str,
    df_date_dim: cudf.DataFrame,
    year: int,
    qoy_max: int,
) -> torch.Tensor:
    """Filter date_dim by year/qoy, join with sales, return sorted unique customer SKs."""
    valid_dates = df_date_dim[
        (df_date_dim["d_year"] == year) & (df_date_dim["d_qoy"] < qoy_max)
    ][["d_date_sk"]]
    joined = df_sales[[cust_col, date_col]].merge(
        valid_dates, left_on=date_col, right_on="d_date_sk"
    )
    cust = joined[cust_col].dropna().unique()
    t = torch.as_tensor(cust.to_cupy(), dtype=torch.int64)
    t, _ = torch.sort(t)
    return t


def run_query(
    tables: dict[str, cudf.DataFrame],
    year: int = 2002,
    qoy_max: int = 4,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT ca_state, cd_gender, cd_marital_status, cd_dep_count, count(*) cnt1,
         min(cd_dep_count) min1, max(cd_dep_count) max1, avg(cd_dep_count) avg1,
         cd_dep_employed_count, count(*) cnt2, min(cd_dep_employed_count) min2,
         max(cd_dep_employed_count) max2, avg(cd_dep_employed_count) avg2,
         cd_dep_college_count, count(*) cnt3, min(cd_dep_college_count),
         max(cd_dep_college_count), avg(cd_dep_college_count)
         FROM customer c, customer_address ca, customer_demographics
         WHERE c.c_current_addr_sk = ca.ca_address_sk
           AND cd_demo_sk = c.c_current_cdemo_sk
           AND EXISTS (store_sales in given year, qoy<qoy_max)
           AND (EXISTS web_sales OR EXISTS catalog_sales)
         GROUP BY 6 cols ORDER BY all GROUP keys LIMIT top_n.
    Description: TPC-DS Q10. Demographic breakdown for customers with store activity
                 plus web or catalog activity in given period.
    Params: year (int), qoy_max (int), top_n (int).
    """
    df_customer = tables["customer"]
    df_customer_address = tables["customer_address"]
    df_customer_demographics = tables["customer_demographics"]
    df_store_sales = tables["store_sales"]
    df_web_sales = tables["web_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_date_dim = tables["date_dim"]

    # Build sorted unique customer-SK sets for each EXISTS subquery
    ss_set = _filter_sales_customers(
        df_store_sales, "ss_customer_sk", "ss_sold_date_sk",
        df_date_dim, year, qoy_max,
    )
    ws_set = _filter_sales_customers(
        df_web_sales, "ws_bill_customer_sk", "ws_sold_date_sk",
        df_date_dim, year, qoy_max,
    )
    cs_set = _filter_sales_customers(
        df_catalog_sales, "cs_ship_customer_sk", "cs_sold_date_sk",
        df_date_dim, year, qoy_max,
    )

    # Join customer with customer_address and customer_demographics
    c = df_customer[["c_customer_sk", "c_current_addr_sk", "c_current_cdemo_sk"]]
    ca = df_customer_address[["ca_address_sk", "ca_state"]]
    cd = df_customer_demographics[[
        "cd_demo_sk", "cd_gender", "cd_marital_status",
        "cd_dep_count", "cd_dep_employed_count", "cd_dep_college_count",
    ]]

    j = c.merge(ca, left_on="c_current_addr_sk", right_on="ca_address_sk")
    j = j.merge(cd, left_on="c_current_cdemo_sk", right_on="cd_demo_sk")

    # Apply EXISTS mask via torch core
    c_sk_t = torch.as_tensor(j["c_customer_sk"].to_cupy(), dtype=torch.int64)
    mask_t = _query_core(c_sk_t, ss_set, ws_set, cs_set)

    mask_series = cudf.Series(cupy.asarray(mask_t))
    j = j[mask_series].reset_index(drop=True)

    # Group-by aggregations
    group_cols = [
        "ca_state", "cd_gender", "cd_marital_status",
        "cd_dep_count", "cd_dep_employed_count", "cd_dep_college_count",
    ]
    g = j.groupby(group_cols, dropna=False).agg(
        cnt1=("cd_dep_count", "count"),
        min1=("cd_dep_count", "min"),
        max1=("cd_dep_count", "max"),
        avg1=("cd_dep_count", "mean"),
        min2=("cd_dep_employed_count", "min"),
        max2=("cd_dep_employed_count", "max"),
        avg2=("cd_dep_employed_count", "mean"),
        min3=("cd_dep_college_count", "min"),
        max3=("cd_dep_college_count", "max"),
        avg3=("cd_dep_college_count", "mean"),
    ).reset_index()

    g["cnt2"] = g["cnt1"]
    g["cnt3"] = g["cnt1"]

    # Order with NULLS FIRST on all group columns ASC
    g = g.sort_values(
        by=group_cols,
        ascending=True,
        na_position="first",
    ).head(top_n).reset_index(drop=True)

    out = cudf.DataFrame({
        "ca_state": g["ca_state"],
        "cd_gender": g["cd_gender"],
        "cd_marital_status": g["cd_marital_status"],
        "cd_dep_count": g["cd_dep_count"],
        "cnt1": g["cnt1"],
        "min1": g["min1"],
        "max1": g["max1"],
        "avg1": g["avg1"],
        "cd_dep_employed_count": g["cd_dep_employed_count"],
        "cnt2": g["cnt2"],
        "min2": g["min2"],
        "max2": g["max2"],
        "avg2": g["avg2"],
        "cd_dep_college_count": g["cd_dep_college_count"],
        "cnt3": g["cnt3"],
        "min(cd_dep_college_count)": g["min3"],
        "max(cd_dep_college_count)": g["max3"],
        "avg(cd_dep_college_count)": g["avg3"],
    })
    return out
