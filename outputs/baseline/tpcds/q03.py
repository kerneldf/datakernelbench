import torch
import cudf

def _query_core(
    d_year: torch.Tensor,
    i_brand_id: torch.Tensor,
    ss_ext_sales_price: torch.Tensor,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Mask out NaNs in price (treat as 0 for sum)
    price = ss_ext_sales_price.to(torch.float64)
    price = torch.where(torch.isnan(price), torch.zeros_like(price), price)

    d_year64 = d_year.to(torch.int64)
    brand64 = i_brand_id.to(torch.int64)
    composite = d_year64 * 100000000 + (brand64 + 50000000)
    unique_keys, inverse = torch.unique(composite, return_inverse=True)
    sums = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=price.device)
    sums.scatter_add_(0, inverse, price)

    g_year = (unique_keys // 100000000).to(torch.int64)
    g_brand = (unique_keys % 100000000 - 50000000).to(torch.int64)

    n_groups = unique_keys.shape[0]
    first_idx = torch.full((n_groups,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=composite.device)
    arange_idx = torch.arange(composite.shape[0], dtype=torch.int64, device=composite.device)
    first_idx.scatter_reduce_(0, inverse, arange_idx, reduce="amin", include_self=True)

    # Sort: d_year ASC, sum DESC, brand_id ASC
    order = torch.argsort(g_brand, stable=True)
    g_year_s = g_year[order]; g_brand_s = g_brand[order]; sums_s = sums[order]; first_idx_s = first_idx[order]
    order2 = torch.argsort(-sums_s, stable=True)
    g_year_s = g_year_s[order2]; g_brand_s = g_brand_s[order2]; sums_s = sums_s[order2]; first_idx_s = first_idx_s[order2]
    order3 = torch.argsort(g_year_s, stable=True)
    g_year_s = g_year_s[order3]; g_brand_s = g_brand_s[order3]; sums_s = sums_s[order3]; first_idx_s = first_idx_s[order3]

    k = min(top_n, g_year_s.shape[0])
    return g_year_s[:k], g_brand_s[:k], sums_s[:k], first_idx_s[:k]


def run_query(
    tables: dict[str, cudf.DataFrame],
    manufact_id: int = 128,
    moy: int = 11,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT dt.d_year, item.i_brand_id brand_id, item.i_brand brand, sum(ss_ext_sales_price) sum_agg
         FROM date_dim dt, store_sales, item
         WHERE dt.d_date_sk = store_sales.ss_sold_date_sk AND store_sales.ss_item_sk = item.i_item_sk
           AND item.i_manufact_id = 128 AND dt.d_moy = 11
         GROUP BY dt.d_year, item.i_brand, item.i_brand_id
         ORDER BY dt.d_year, sum_agg DESC, brand_id LIMIT 100;
    Description: Top brands by total ext sales price in November across years for a given manufacturer.
    Params:
      manufact_id (int): item.i_manufact_id filter literal.
      moy (int): dt.d_moy filter literal.
      top_n (int): LIMIT literal.
    """
    df_date_dim = tables["date_dim"]
    df_store_sales = tables["store_sales"]
    df_item = tables["item"]

    # Filter date_dim by month-of-year (drop NaN d_moy)
    dt_f = df_date_dim.dropna(subset=["d_moy"])
    dt_f = dt_f[dt_f["d_moy"] == moy][["d_date_sk", "d_year"]]
    dt_f = dt_f.dropna(subset=["d_date_sk", "d_year"])

    # Filter item by manufact_id
    it_f = df_item.dropna(subset=["i_manufact_id"])
    it_f = it_f[it_f["i_manufact_id"] == manufact_id][["i_item_sk", "i_brand", "i_brand_id"]]
    it_f = it_f.dropna(subset=["i_item_sk", "i_brand_id"])

    # Drop store_sales rows with null join keys
    ss = df_store_sales[["ss_sold_date_sk", "ss_item_sk", "ss_ext_sales_price"]].dropna(
        subset=["ss_sold_date_sk", "ss_item_sk"]
    )

    # Join store_sales with item
    ss_item = ss.merge(it_f, left_on="ss_item_sk", right_on="i_item_sk")

    # Join with filtered date_dim
    joined = ss_item.merge(dt_f, left_on="ss_sold_date_sk", right_on="d_date_sk")

    # Fill NaN price with 0 at cuDF level too
    joined["ss_ext_sales_price"] = joined["ss_ext_sales_price"].fillna(0).astype("float64")

    d_year_t = torch.as_tensor(joined["d_year"].astype("int64").to_cupy(), dtype=torch.int64)
    i_brand_id_t = torch.as_tensor(joined["i_brand_id"].astype("int64").to_cupy(), dtype=torch.int64)
    ss_ext_sales_price_t = torch.as_tensor(joined["ss_ext_sales_price"].to_cupy(), dtype=torch.float64)

    g_year, g_brand_id, g_sum, first_idx = _query_core(
        d_year_t, i_brand_id_t, ss_ext_sales_price_t, top_n
    )

    brand_series = joined["i_brand"].reset_index(drop=True)
    first_idx_cudf = cudf.Series(first_idx)
    brand_picked = brand_series.iloc[first_idx_cudf].reset_index(drop=True)

    return cudf.DataFrame({
        "d_year": g_year,
        "brand_id": g_brand_id,
        "brand": brand_picked,
        "sum_agg": g_sum,
    })
