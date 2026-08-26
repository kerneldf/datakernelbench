import torch
import cudf

def _query_core(
    brand_id: torch.Tensor,
    brand_code: torch.Tensor,
    t_hour: torch.Tensor,
    t_minute: torch.Tensor,
    ext_price: torch.Tensor,
    price_isnull: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    keys = torch.stack([brand_id, brand_code, t_hour, t_minute], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    n_groups = unique_keys.shape[0]

    # Sum (treating NULLs as 0)
    sums = torch.zeros(n_groups, dtype=ext_price.dtype, device=ext_price.device)
    sums.scatter_add_(0, inverse, ext_price)

    # Count of non-null entries per group; if 0 -> SUM is NULL.
    non_null = (~price_isnull).to(torch.int64)
    nn_count = torch.zeros(n_groups, dtype=torch.int64, device=ext_price.device)
    nn_count.scatter_add_(0, inverse, non_null)
    is_null_group = nn_count == 0

    g_brand_id = unique_keys[:, 0]
    g_brand_code = unique_keys[:, 1]
    g_hour = unique_keys[:, 2]
    g_minute = unique_keys[:, 3]

    # For ordering: NULLS FIRST on DESC means NULLs appear first.
    # Build a sort key where NULL groups sort before any non-null sums.
    # We'll do stable multi-key sort. Use a sort value: replace NULL with +inf for DESC NULLS FIRST.
    sort_sum = torch.where(is_null_group, torch.full_like(sums, float("inf")), sums)

    idx = torch.argsort(g_hour, stable=True)
    g_brand_id = g_brand_id[idx]; g_brand_code = g_brand_code[idx]
    g_hour = g_hour[idx]; g_minute = g_minute[idx]
    sums = sums[idx]; is_null_group = is_null_group[idx]; sort_sum = sort_sum[idx]

    idx = torch.argsort(g_brand_id, stable=True)
    g_brand_id = g_brand_id[idx]; g_brand_code = g_brand_code[idx]
    g_hour = g_hour[idx]; g_minute = g_minute[idx]
    sums = sums[idx]; is_null_group = is_null_group[idx]; sort_sum = sort_sum[idx]

    idx = torch.argsort(sort_sum, stable=True, descending=True)
    g_brand_id = g_brand_id[idx]; g_brand_code = g_brand_code[idx]
    g_hour = g_hour[idx]; g_minute = g_minute[idx]
    sums = sums[idx]; is_null_group = is_null_group[idx]

    return g_brand_id, g_brand_code, g_hour, g_minute, sums, is_null_group


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_moy_val: int = 11,
    d_year_val: int = 1999,
    i_manager_id_val: int = 1,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_brand_id brand_id, i_brand brand, t_hour, t_minute, sum(ext_price) ext_price
         FROM item, (web_sales/catalog_sales/store_sales UNION ALL joined with date_dim
         on d_moy=11 and d_year=1999) tmp, time_dim
         WHERE sold_item_sk = i_item_sk AND i_manager_id=1 AND time_sk = t_time_sk
         AND (t_meal_time='breakfast' OR t_meal_time='dinner')
         GROUP BY i_brand, i_brand_id, t_hour, t_minute
         ORDER BY ext_price DESC NULLS FIRST, i_brand_id ASC NULLS FIRST, t_hour ASC NULLS FIRST;
    Description: TPC-DS Q71 — total ext sales price per brand and time-of-day, across
                 web/catalog/store sales for a given month/year, restricted to breakfast/dinner times.
                 Preserves SQL NULL semantics for SUM (all-NULL group -> NULL).
    Params:
      d_moy_val (int): month-of-year filter for date_dim.
      d_year_val (int): year filter for date_dim.
      i_manager_id_val (int): manager id filter for item.
    """
    df_item = tables["item"]
    df_time_dim = tables["time_dim"]
    df_date_dim = tables["date_dim"]
    df_web_sales = tables["web_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_store_sales = tables["store_sales"]

    dd = df_date_dim[
        (df_date_dim["d_moy"] == d_moy_val) & (df_date_dim["d_year"] == d_year_val)
    ][["d_date_sk"]]

    ws = df_web_sales[["ws_sold_date_sk", "ws_ext_sales_price", "ws_item_sk", "ws_sold_time_sk"]].merge(
        dd, left_on="ws_sold_date_sk", right_on="d_date_sk"
    )[["ws_ext_sales_price", "ws_item_sk", "ws_sold_time_sk"]].rename(
        columns={
            "ws_ext_sales_price": "ext_price",
            "ws_item_sk": "sold_item_sk",
            "ws_sold_time_sk": "time_sk",
        }
    )

    cs = df_catalog_sales[["cs_sold_date_sk", "cs_ext_sales_price", "cs_item_sk", "cs_sold_time_sk"]].merge(
        dd, left_on="cs_sold_date_sk", right_on="d_date_sk"
    )[["cs_ext_sales_price", "cs_item_sk", "cs_sold_time_sk"]].rename(
        columns={
            "cs_ext_sales_price": "ext_price",
            "cs_item_sk": "sold_item_sk",
            "cs_sold_time_sk": "time_sk",
        }
    )

    ss = df_store_sales[["ss_sold_date_sk", "ss_ext_sales_price", "ss_item_sk", "ss_sold_time_sk"]].merge(
        dd, left_on="ss_sold_date_sk", right_on="d_date_sk"
    )[["ss_ext_sales_price", "ss_item_sk", "ss_sold_time_sk"]].rename(
        columns={
            "ss_ext_sales_price": "ext_price",
            "ss_item_sk": "sold_item_sk",
            "ss_sold_time_sk": "time_sk",
        }
    )

    tmp = cudf.concat([ws, cs, ss], ignore_index=True)

    td = df_time_dim[
        (df_time_dim["t_meal_time"] == "breakfast") | (df_time_dim["t_meal_time"] == "dinner")
    ][["t_time_sk", "t_hour", "t_minute"]]

    it = df_item[df_item["i_manager_id"] == i_manager_id_val][["i_item_sk", "i_brand", "i_brand_id"]]

    j1 = tmp.merge(it, left_on="sold_item_sk", right_on="i_item_sk")
    j2 = j1.merge(td, left_on="time_sk", right_on="t_time_sk")

    j2 = j2[["i_brand", "i_brand_id", "t_hour", "t_minute", "ext_price"]]

    brand_cat = j2["i_brand"].astype("category")
    brand_codes = brand_cat.cat.codes.astype("int32")
    brand_categories = brand_cat.cat.categories

    price_isnull_series = j2["ext_price"].isnull().astype("int8")

    brand_id_t = torch.as_tensor(j2["i_brand_id"].fillna(-1).astype("int64").to_cupy())
    brand_code_t = torch.as_tensor(brand_codes.to_cupy(), dtype=torch.int64)
    t_hour_t = torch.as_tensor(j2["t_hour"].fillna(-1).astype("int64").to_cupy())
    t_minute_t = torch.as_tensor(j2["t_minute"].fillna(-1).astype("int64").to_cupy())
    price_t = torch.as_tensor(j2["ext_price"].fillna(0).astype("float64").to_cupy(), dtype=torch.float64)
    price_isnull_t = torch.as_tensor(price_isnull_series.to_cupy()).to(torch.bool)

    g_brand_id, g_brand_code, g_hour, g_minute, g_sum, g_is_null = _query_core(
        brand_id_t, brand_code_t, t_hour_t, t_minute_t, price_t, price_isnull_t
    )

    # Build ext_price as nullable float64 with NaN where group is all-null,
    # then mask to NULL using cudf nullable semantics.
    sums_series = cudf.Series(g_sum).astype("float64")
    null_mask_series = cudf.Series(g_is_null)
    # Where null_mask is True, set to NaN; cudf treats NaN as NaN (not NULL).
    # Use .mask to convert to NULL.
    ext_price_series = sums_series.mask(null_mask_series)

    result = cudf.DataFrame(
        {
            "brand_id": cudf.Series(g_brand_id).astype("int64"),
            "brand_code": cudf.Series(g_brand_code).astype("int32"),
            "t_hour": cudf.Series(g_hour).astype("int64"),
            "t_minute": cudf.Series(g_minute).astype("int64"),
            "ext_price": ext_price_series,
        }
    )

    cats_df = cudf.DataFrame(
        {
            "brand_code": cudf.Series(range(len(brand_categories)), dtype="int32"),
            "brand": cudf.Series(brand_categories),
        }
    )
    result["__order"] = cudf.Series(range(len(result)), dtype="int64")
    result = result.merge(cats_df, on="brand_code", how="left").sort_values("__order").reset_index(drop=True)
    result = result[["brand_id", "brand", "t_hour", "t_minute", "ext_price"]]
    return result
