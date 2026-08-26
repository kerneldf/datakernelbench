import torch
import cudf
import typing


def _avg_by_group(values: torch.Tensor, inv: torch.Tensor, n_groups: int) -> torch.Tensor:
    device = values.device
    valid = ~torch.isnan(values)
    safe_vals = torch.where(valid, values, torch.zeros_like(values))
    sums = torch.zeros(n_groups, dtype=torch.float64, device=device).scatter_add_(
        0, inv, safe_vals.to(torch.float64)
    )
    cnts = torch.zeros(n_groups, dtype=torch.float64, device=device).scatter_add_(
        0, inv, valid.to(torch.float64)
    )
    # avoid division by zero -> NaN (matches SQL: avg of all-null = NULL = NaN)
    return sums / cnts


def _avg_all(values: torch.Tensor) -> torch.Tensor:
    valid = ~torch.isnan(values)
    safe_vals = torch.where(valid, values, torch.zeros_like(values))
    s = safe_vals.to(torch.float64).sum()
    c = valid.to(torch.float64).sum()
    return (s / c).reshape(1)


def _query_core(
    item_code: torch.Tensor,
    state_code: torch.Tensor,
    agg1: torch.Tensor,
    agg2: torch.Tensor,
    agg3: torch.Tensor,
    agg4: torch.Tensor,
    n_states: int,
) -> tuple[torch.Tensor, ...]:
    item64 = item_code.to(torch.int64)
    state64 = state_code.to(torch.int64)
    ns = int(n_states) if n_states > 0 else 1

    # Group 1: by (item, state)
    combined1 = item64 * ns + state64
    uniq1, inv1 = torch.unique(combined1, return_inverse=True)
    n1 = uniq1.numel()
    g1_item = (uniq1 // ns).to(torch.int64)
    g1_state = (uniq1 % ns).to(torch.int64)
    g1_a1 = _avg_by_group(agg1, inv1, n1)
    g1_a2 = _avg_by_group(agg2, inv1, n1)
    g1_a3 = _avg_by_group(agg3, inv1, n1)
    g1_a4 = _avg_by_group(agg4, inv1, n1)

    # Group 2: by item only
    uniq2, inv2 = torch.unique(item64, return_inverse=True)
    n2 = uniq2.numel()
    g2_item = uniq2
    g2_a1 = _avg_by_group(agg1, inv2, n2)
    g2_a2 = _avg_by_group(agg2, inv2, n2)
    g2_a3 = _avg_by_group(agg3, inv2, n2)
    g2_a4 = _avg_by_group(agg4, inv2, n2)

    # Group 3: ungrouped
    g3_a1 = _avg_all(agg1)
    g3_a2 = _avg_all(agg2)
    g3_a3 = _avg_all(agg3)
    g3_a4 = _avg_all(agg4)

    return (
        g1_item, g1_state, g1_a1, g1_a2, g1_a3, g1_a4,
        g2_item, g2_a1, g2_a2, g2_a3, g2_a4,
        g3_a1, g3_a2, g3_a3, g3_a4,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    gender: str = "M",
    marital_status: str = "S",
    education_status: str = "College",
    year: int = 2002,
    state: str = "TN",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q27 - rollup style averages of store_sales aggregates over
         (i_item_id, s_state), (i_item_id), () groupings.
    Description: Joins store_sales with customer_demographics, date_dim, store, item;
                 filters by demographics, year, state; computes avg of qty/list_price/
                 coupon_amt/sales_price across three group levels and unions them.
    Params:
      gender (str): cd_gender filter.
      marital_status (str): cd_marital_status filter.
      education_status (str): cd_education_status filter.
      year (int): d_year filter.
      state (str): s_state filter.
      limit (int): row limit on final ordered output.
    """
    df_store_sales = tables["store_sales"]
    df_customer_demographics = tables["customer_demographics"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_item = tables["item"]

    cd = df_customer_demographics[
        (df_customer_demographics["cd_gender"] == gender)
        & (df_customer_demographics["cd_marital_status"] == marital_status)
        & (df_customer_demographics["cd_education_status"] == education_status)
    ][["cd_demo_sk"]]

    dd = df_date_dim[df_date_dim["d_year"] == year][["d_date_sk"]]
    st = df_store[df_store["s_state"] == state][["s_store_sk", "s_state"]]
    it = df_item[["i_item_sk", "i_item_id"]]

    ss = df_store_sales[[
        "ss_sold_date_sk", "ss_item_sk", "ss_store_sk", "ss_cdemo_sk",
        "ss_quantity", "ss_list_price", "ss_coupon_amt", "ss_sales_price",
    ]]

    j = ss.merge(cd, left_on="ss_cdemo_sk", right_on="cd_demo_sk")
    j = j.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j = j.merge(st, left_on="ss_store_sk", right_on="s_store_sk")
    j = j.merge(it, left_on="ss_item_sk", right_on="i_item_sk")

    if len(j) == 0:
        return cudf.DataFrame({
            "i_item_id": cudf.Series([], dtype="object"),
            "s_state": cudf.Series([], dtype="object"),
            "g_state": cudf.Series([], dtype="int32"),
            "agg1": cudf.Series([], dtype="float64"),
            "agg2": cudf.Series([], dtype="float64"),
            "agg3": cudf.Series([], dtype="float64"),
            "agg4": cudf.Series([], dtype="float64"),
        })

    # Encode strings; fill nulls with sentinel codes that won't lose info because
    # i_item_id should not be null in joined results, and s_state is filtered.
    item_cat = j["i_item_id"].astype("category")
    item_codes = item_cat.cat.codes.astype("int64")
    item_categories = item_cat.cat.categories

    state_cat = j["s_state"].astype("category")
    state_codes = state_cat.cat.codes.astype("int64")
    state_categories = state_cat.cat.categories

    n_states = int(len(state_categories))

    # Fill NaN in numeric aggregates with NaN (already there); ensure float64
    agg1_series = j["ss_quantity"].astype("float64")
    agg2_series = j["ss_list_price"].astype("float64")
    agg3_series = j["ss_coupon_amt"].astype("float64")
    agg4_series = j["ss_sales_price"].astype("float64")

    # Replace nulls with NaN explicitly via fillna only if not already NaN representation
    agg1_series = agg1_series.fillna(float("nan"))
    agg2_series = agg2_series.fillna(float("nan"))
    agg3_series = agg3_series.fillna(float("nan"))
    agg4_series = agg4_series.fillna(float("nan"))

    item_code_t = torch.as_tensor(item_codes.to_cupy(), dtype=torch.int64)
    state_code_t = torch.as_tensor(state_codes.to_cupy(), dtype=torch.int64)
    agg1_t = torch.as_tensor(agg1_series.to_cupy(), dtype=torch.float64)
    agg2_t = torch.as_tensor(agg2_series.to_cupy(), dtype=torch.float64)
    agg3_t = torch.as_tensor(agg3_series.to_cupy(), dtype=torch.float64)
    agg4_t = torch.as_tensor(agg4_series.to_cupy(), dtype=torch.float64)

    out = _query_core(
        item_code_t, state_code_t,
        agg1_t, agg2_t, agg3_t, agg4_t,
        n_states,
    )
    (
        g1_item, g1_state, g1_a1, g1_a2, g1_a3, g1_a4,
        g2_item, g2_a1, g2_a2, g2_a3, g2_a4,
        g3_a1, g3_a2, g3_a3, g3_a4,
    ) = out

    item_cat_series = cudf.Series(item_categories)
    state_cat_series = cudf.Series(state_categories)

    g1_item_idx = cudf.Series(g1_item)
    g1_state_idx = cudf.Series(g1_state)
    g1_item_id = item_cat_series.take(g1_item_idx).reset_index(drop=True)
    g1_s_state = state_cat_series.take(g1_state_idx).reset_index(drop=True)
    n1 = len(g1_item_id)
    df1 = cudf.DataFrame({
        "i_item_id": g1_item_id,
        "s_state": g1_s_state,
        "g_state": cudf.Series([0] * n1, dtype="int32"),
        "agg1": cudf.Series(g1_a1),
        "agg2": cudf.Series(g1_a2),
        "agg3": cudf.Series(g1_a3),
        "agg4": cudf.Series(g1_a4),
    })

    g2_item_idx = cudf.Series(g2_item)
    g2_item_id = item_cat_series.take(g2_item_idx).reset_index(drop=True)
    n2 = len(g2_item_id)
    df2 = cudf.DataFrame({
        "i_item_id": g2_item_id,
        "s_state": cudf.Series([None] * n2, dtype="object"),
        "g_state": cudf.Series([1] * n2, dtype="int32"),
        "agg1": cudf.Series(g2_a1),
        "agg2": cudf.Series(g2_a2),
        "agg3": cudf.Series(g2_a3),
        "agg4": cudf.Series(g2_a4),
    })

    df3 = cudf.DataFrame({
        "i_item_id": cudf.Series([None], dtype="object"),
        "s_state": cudf.Series([None], dtype="object"),
        "g_state": cudf.Series([1], dtype="int32"),
        "agg1": cudf.Series(g3_a1),
        "agg2": cudf.Series(g3_a2),
        "agg3": cudf.Series(g3_a3),
        "agg4": cudf.Series(g3_a4),
    })

    result = cudf.concat([df1, df2, df3], ignore_index=True)
    result = result.sort_values(
        by=["i_item_id", "s_state"],
        na_position="first",
    ).reset_index(drop=True)
    result = result.head(limit)

    return result
