import torch
import cudf

def _query_core(
    brand_ids: torch.Tensor,
    ext_prices: torch.Tensor,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Filter out NaN prices (NULLs) so they don't poison the sum
    valid = ~torch.isnan(ext_prices)
    brand_ids = brand_ids[valid]
    ext_prices = ext_prices[valid]

    unique_ids, inverse = torch.unique(brand_ids, return_inverse=True)
    sums = torch.zeros(unique_ids.shape[0], dtype=ext_prices.dtype, device=ext_prices.device)
    sums.scatter_add_(0, inverse, ext_prices)

    # Sort: ext_price DESC, brand_id ASC (stable two-pass)
    order1 = torch.argsort(unique_ids, stable=True)
    ids_s1 = unique_ids[order1]
    sums_s1 = sums[order1]
    order2 = torch.argsort(sums_s1, descending=True, stable=True)
    final_ids = ids_s1[order2]
    final_sums = sums_s1[order2]

    k = min(top_n, final_ids.shape[0])
    return final_ids[:k], final_sums[:k]


def run_query(tables: dict[str, cudf.DataFrame], manager_id: int = 28, moy: int = 11, year: int = 1999, top_n: int = 100) -> cudf.DataFrame:
    """
    SQL: SELECT i_brand_id brand_id, i_brand brand, sum(ss_ext_sales_price) ext_price
         FROM date_dim, store_sales, item
         WHERE d_date_sk = ss_sold_date_sk AND ss_item_sk = i_item_sk
           AND i_manager_id=28 AND d_moy=11 AND d_year=1999
         GROUP BY i_brand, i_brand_id
         ORDER BY ext_price DESC, i_brand_id ASC LIMIT 100;
    Description: Top brands by extended sales price for a given month/year filtered by item manager.
    Params:
      manager_id (int): item manager filter.
      moy (int): month of year filter.
      year (int): year filter.
      top_n (int): rows to return.
    """
    df_date_dim = tables["date_dim"]
    df_store_sales = tables["store_sales"]
    df_item = tables["item"]

    dd = df_date_dim[(df_date_dim["d_moy"] == moy) & (df_date_dim["d_year"] == year)][["d_date_sk"]]
    it = df_item[df_item["i_manager_id"] == manager_id][["i_item_sk", "i_brand", "i_brand_id"]]

    ss = df_store_sales[["ss_sold_date_sk", "ss_item_sk", "ss_ext_sales_price"]]
    # Drop nulls in join keys and price to avoid NaN propagation
    ss = ss.dropna(subset=["ss_sold_date_sk", "ss_item_sk", "ss_ext_sales_price"])
    dd = dd.dropna(subset=["d_date_sk"])
    it = it.dropna(subset=["i_item_sk", "i_brand_id"])

    j1 = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j2 = j1.merge(it, left_on="ss_item_sk", right_on="i_item_sk")

    brand_ids_t = torch.as_tensor(j2["i_brand_id"].astype("int64").to_cupy(), dtype=torch.int64)
    ext_prices_t = torch.as_tensor(j2["ss_ext_sales_price"].astype("float64").to_cupy(), dtype=torch.float64)

    final_ids, final_sums = _query_core(brand_ids_t, ext_prices_t, top_n)

    n = final_ids.shape[0]

    brand_map = j2[["i_brand_id", "i_brand"]].drop_duplicates(subset=["i_brand_id"])

    result_df = cudf.DataFrame({
        "_order": cudf.Series(list(range(n)), dtype="int64"),
        "brand_id": cudf.Series(final_ids),
        "ext_price": cudf.Series(final_sums),
    })

    merged = result_df.merge(brand_map, left_on="brand_id", right_on="i_brand_id", how="left")
    merged = merged.sort_values("_order").reset_index(drop=True)

    return cudf.DataFrame({
        "brand_id": merged["brand_id"],
        "brand": merged["i_brand"],
        "ext_price": merged["ext_price"],
    })
