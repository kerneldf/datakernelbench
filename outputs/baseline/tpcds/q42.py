import torch
import cudf


def _query_core(
    ss_ext_sales_price: torch.Tensor,
    i_category_id: torch.Tensor,
    d_year: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    year64 = d_year.to(torch.int64)
    cat64 = i_category_id.to(torch.int64)
    packed = (year64 << 32) | (cat64 & 0xFFFFFFFF)

    uniq, inverse = torch.unique(packed, return_inverse=True)
    sums = torch.zeros(uniq.shape[0], dtype=ss_ext_sales_price.dtype, device=ss_ext_sales_price.device)
    sums.scatter_add_(0, inverse, ss_ext_sales_price)

    out_year = (uniq >> 32).to(torch.int64)
    out_cat = (uniq & 0xFFFFFFFF).to(torch.int64)
    return out_year, out_cat, sums, inverse


def run_query(
    tables: dict[str, cudf.DataFrame],
    manager_id: int = 1,
    d_moy_val: int = 11,
    d_year_val: int = 2000,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT dt.d_year, item.i_category_id, item.i_category, sum(ss_ext_sales_price)
         FROM date_dim dt, store_sales, item
         WHERE dt.d_date_sk = store_sales.ss_sold_date_sk
           AND store_sales.ss_item_sk = item.i_item_sk
           AND item.i_manager_id = 1 AND dt.d_moy=11 AND dt.d_year=2000
         GROUP BY dt.d_year, item.i_category_id, item.i_category
         ORDER BY sum(ss_ext_sales_price) DESC, dt.d_year, item.i_category_id, item.i_category
         LIMIT 100;
    Description: Aggregates store_sales ext sales price by year/category for a given month/year/manager.
    Params:
      manager_id (int): item manager filter.
      d_moy_val (int): month-of-year filter.
      d_year_val (int): year filter.
      top_n (int): result row limit.
    """
    df_date_dim = tables["date_dim"]
    df_store_sales = tables["store_sales"]
    df_item = tables["item"]

    dt_f = df_date_dim[(df_date_dim["d_moy"] == d_moy_val) & (df_date_dim["d_year"] == d_year_val)][
        ["d_date_sk", "d_year"]
    ]

    item_f = df_item[df_item["i_manager_id"] == manager_id][
        ["i_item_sk", "i_category_id", "i_category"]
    ]

    ss = df_store_sales[["ss_sold_date_sk", "ss_item_sk", "ss_ext_sales_price"]]
    # Drop nulls from join keys and value column to avoid NaN propagation
    ss = ss.dropna(subset=["ss_sold_date_sk", "ss_item_sk", "ss_ext_sales_price"])
    item_f = item_f.dropna(subset=["i_item_sk", "i_category_id"])

    j1 = ss.merge(dt_f, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j2 = j1.merge(item_f, left_on="ss_item_sk", right_on="i_item_sk")

    if len(j2) == 0:
        return cudf.DataFrame({
            "d_year": cudf.Series([], dtype="int64"),
            "i_category_id": cudf.Series([], dtype="int64"),
            "i_category": cudf.Series([], dtype="object"),
            "sum(ss_ext_sales_price)": cudf.Series([], dtype="float64"),
        })

    j2 = j2.reset_index(drop=True)

    ss_ext_sales_price_t = torch.as_tensor(
        j2["ss_ext_sales_price"].astype("float64").to_cupy(), dtype=torch.float64
    )
    i_category_id_t = torch.as_tensor(
        j2["i_category_id"].astype("int64").to_cupy(), dtype=torch.int64
    )
    d_year_t = torch.as_tensor(j2["d_year"].astype("int64").to_cupy(), dtype=torch.int64)

    out_year_t, out_cat_t, sums_t, inverse_t = _query_core(
        ss_ext_sales_price_t, i_category_id_t, d_year_t
    )

    inverse_series = cudf.Series(inverse_t)
    cat_series = j2["i_category"]
    tmp = cudf.DataFrame({"grp": inverse_series, "cat": cat_series})
    first_cat = tmp.drop_duplicates(subset=["grp"]).sort_values("grp").reset_index(drop=True)
    cat_per_group = first_cat["cat"]

    result = cudf.DataFrame({
        "d_year": cudf.Series(out_year_t),
        "i_category_id": cudf.Series(out_cat_t),
        "i_category": cat_per_group,
        "sum(ss_ext_sales_price)": cudf.Series(sums_t),
    })

    result = result.sort_values(
        by=["sum(ss_ext_sales_price)", "d_year", "i_category_id", "i_category"],
        ascending=[False, True, True, True],
    ).head(top_n).reset_index(drop=True)

    return result
