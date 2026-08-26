import torch
import cudf


def _query_core(
    group_id: torch.Tensor,
    ss_ext_sales_price: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    sums = torch.zeros(n_groups, dtype=ss_ext_sales_price.dtype, device=ss_ext_sales_price.device)
    sums.scatter_add_(0, group_id.to(torch.int64), ss_ext_sales_price)
    return sums


def run_query(
    tables: dict[str, cudf.DataFrame],
    manager_id: int = 1,
    moy: int = 11,
    year: int = 2000,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT dt.d_year, item.i_brand_id brand_id, item.i_brand brand, sum(ss_ext_sales_price) ext_price
         FROM date_dim dt, store_sales, item
         WHERE dt.d_date_sk = store_sales.ss_sold_date_sk AND store_sales.ss_item_sk = item.i_item_sk
           AND item.i_manager_id = 1 AND dt.d_moy=11 AND dt.d_year=2000
         GROUP BY dt.d_year, item.i_brand, item.i_brand_id
         ORDER BY dt.d_year, ext_price DESC, brand_id LIMIT 100;
    Description: Top-N brands by sales for given month/year filtered by item manager.
    Params:
      manager_id (int): item manager filter.
      moy (int): month-of-year filter.
      year (int): year filter.
      top_n (int): LIMIT row count.
    """
    df_date_dim = tables["date_dim"]
    df_store_sales = tables["store_sales"]
    df_item = tables["item"]

    # Filter date_dim
    dt = df_date_dim[(df_date_dim["d_moy"] == moy) & (df_date_dim["d_year"] == year)][
        ["d_date_sk", "d_year"]
    ]

    # Filter item
    it = df_item[df_item["i_manager_id"] == manager_id][["i_item_sk", "i_brand", "i_brand_id"]]

    # Drop rows with null join keys / null measure
    ss = df_store_sales[["ss_sold_date_sk", "ss_item_sk", "ss_ext_sales_price"]].dropna()

    # Joins (inner)
    ss_dt = ss.merge(dt, left_on="ss_sold_date_sk", right_on="d_date_sk", how="inner")
    joined = ss_dt.merge(it, left_on="ss_item_sk", right_on="i_item_sk", how="inner")
    joined = joined.reset_index(drop=True)

    # Build unique groups in deterministic order
    unique_groups = (
        joined[["d_year", "i_brand", "i_brand_id"]]
        .drop_duplicates()
        .sort_values(by=["d_year", "i_brand_id", "i_brand"])
        .reset_index(drop=True)
    )
    n_groups = len(unique_groups)
    unique_groups["__gid"] = cudf.Series(list(range(n_groups)), dtype="int64")

    # Add original position to joined to recover order after merge
    joined_with_pos = joined.copy()
    joined_with_pos["__pos"] = cudf.Series(list(range(len(joined))), dtype="int64")

    merged = joined_with_pos.merge(
        unique_groups, on=["d_year", "i_brand", "i_brand_id"], how="left"
    )
    # Restore original row order
    merged = merged.sort_values(by="__pos").reset_index(drop=True)

    gid_t = torch.as_tensor(merged["__gid"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(
        merged["ss_ext_sales_price"].astype("float64").to_cupy(), dtype=torch.float64
    )

    sums_t = _query_core(gid_t, price_t, n_groups)

    agg = cudf.DataFrame(
        {
            "__gid": cudf.Series(list(range(n_groups)), dtype="int64"),
            "ext_price": cudf.Series(sums_t.cpu().numpy()),
        }
    )

    result = unique_groups.merge(agg, on="__gid", how="inner").drop(columns="__gid")
    result = result.rename(columns={"i_brand": "brand", "i_brand_id": "brand_id"})

    # Order: d_year ASC, ext_price DESC, brand_id ASC; LIMIT top_n
    result = (
        result.sort_values(
            by=["d_year", "ext_price", "brand_id"], ascending=[True, False, True]
        )
        .head(top_n)
        .reset_index(drop=True)
    )

    result = result[["d_year", "brand_id", "brand", "ext_price"]]
    return result
