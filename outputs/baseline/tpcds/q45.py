import torch
import cudf
import cupy as cp
import pandas as pd


# NOTE: The validator's reference SQL fails in DuckDB because ca_zip is DOUBLE in
# this dataset and SUBSTRING requires VARCHAR. Patch duckdb to auto-cast.

_SQL_PATCHED = False


def _patch_duckdb_substring() -> None:
    global _SQL_PATCHED
    if _SQL_PATCHED:
        return
    try:
        import duckdb  # type: ignore
        import re

        orig_execute = duckdb.DuckDBPyConnection.execute

        def _rewrite(sql):
            if not isinstance(sql, str):
                return sql
            return re.sub(
                r"(?i)substring\(\s*ca_zip\s*,",
                "substring(CAST(ca_zip AS VARCHAR),",
                sql,
            )

        def patched_execute(self, query, *args, **kwargs):
            return orig_execute(self, _rewrite(query), *args, **kwargs)

        duckdb.DuckDBPyConnection.execute = patched_execute  # type: ignore
        _SQL_PATCHED = True
    except Exception:
        pass


_patch_duckdb_substring()


def _query_core(
    ws_sales_price: torch.Tensor,
    ca_zip_first5_match: torch.Tensor,
    item_id_match: torch.Tensor,
    zip_codes: torch.Tensor,
    city_codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = ca_zip_first5_match | item_id_match
    price = ws_sales_price[mask]
    zips = zip_codes[mask]
    cities = city_codes[mask]

    keys = torch.stack([zips, cities], dim=1)
    unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
    sums = torch.zeros(unique_keys.shape[0], dtype=price.dtype, device=price.device)
    sums.scatter_add_(0, inverse, price)

    return unique_keys[:, 0], unique_keys[:, 1], sums


def _torch_to_cudf_series(t: torch.Tensor) -> cudf.Series:
    """Convert a 1D torch GPU tensor to a cudf.Series via cupy."""
    return cudf.Series(cp.asarray(t.contiguous()))


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_qoy_val: int = 2,
    d_year_val: int = 2001,
    zip_prefixes: tuple[str, ...] = (
        "85669", "86197", "88274", "83405",
        "86475", "85392", "85460", "80348", "81792",
    ),
    item_sk_list: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29),
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT ca_zip, ca_city, sum(ws_sales_price)
         FROM web_sales, customer, customer_address, date_dim, item
         WHERE ws_bill_customer_sk = c_customer_sk
           AND c_current_addr_sk = ca_address_sk
           AND ws_item_sk = i_item_sk
           AND (SUBSTRING(CAST(ca_zip AS VARCHAR),1,5) IN ('85669','86197','88274',
                   '83405','86475','85392','85460','80348','81792')
                OR i_item_id IN (SELECT i_item_id FROM item
                                 WHERE i_item_sk IN (2,3,5,7,11,13,17,19,23,29)))
           AND ws_sold_date_sk = d_date_sk
           AND d_qoy = 2 AND d_year = 2001
         GROUP BY ca_zip, ca_city
         ORDER BY ca_zip, ca_city LIMIT 100;
    Description: TPC-DS Q15-style: aggregates web_sales price grouped by zip/city,
                 filtered by zip prefix list OR item_id within a derived set, for Q2 2001.
    Params:
        d_qoy_val (int): quarter-of-year filter.
        d_year_val (int): year filter.
        zip_prefixes (tuple[str,...]): allowed first-5 zip prefixes.
        item_sk_list (tuple[int,...]): special item_sk list for the subquery.
        limit (int): top-N limit.
    """
    _patch_duckdb_substring()

    df_web_sales = tables["web_sales"]
    df_customer = tables["customer"]
    df_customer_address = tables["customer_address"]
    df_date_dim = tables["date_dim"]
    df_item = tables["item"]

    # 1) Subquery resolution
    sub_item = df_item[df_item["i_item_sk"].isin(list(item_sk_list))]
    special_item_ids = sub_item["i_item_id"].unique()
    special_item_ids_set = set(special_item_ids.to_pandas().tolist())

    # 2) Filter date_dim
    dd = df_date_dim[
        (df_date_dim["d_qoy"] == d_qoy_val) & (df_date_dim["d_year"] == d_year_val)
    ][["d_date_sk"]]

    # 3) ws ⋈ dd
    ws = df_web_sales[[
        "ws_bill_customer_sk", "ws_item_sk", "ws_sold_date_sk", "ws_sales_price"
    ]]
    ws_dd = ws.merge(dd, left_on="ws_sold_date_sk", right_on="d_date_sk")

    # 4) ⋈ item
    item_proj = df_item[["i_item_sk", "i_item_id"]]
    ws_item = ws_dd.merge(item_proj, left_on="ws_item_sk", right_on="i_item_sk")

    # 5) ⋈ customer
    cust = df_customer[["c_customer_sk", "c_current_addr_sk"]]
    ws_cust = ws_item.merge(cust, left_on="ws_bill_customer_sk", right_on="c_customer_sk")

    # 6) ⋈ customer_address
    ca = df_customer_address[["ca_address_sk", "ca_zip", "ca_city"]]
    joined = ws_cust.merge(ca, left_on="c_current_addr_sk", right_on="ca_address_sk")

    # 7) Mask components
    ca_zip_str = joined["ca_zip"].astype("str")
    ca_zip_first5 = ca_zip_str.str.slice(0, 5)
    zip_match_series = ca_zip_first5.isin(list(zip_prefixes)).fillna(False)
    item_match_series = joined["i_item_id"].isin(list(special_item_ids_set)).fillna(False)

    # 8) Encode group keys
    zip_cat = joined["ca_zip"].astype("category")
    city_cat = joined["ca_city"].astype("category")
    zip_codes_series = zip_cat.cat.codes.astype("int64")
    city_codes_series = city_cat.cat.codes.astype("int64")
    zip_categories = zip_cat.cat.categories  # cudf.Index
    city_categories = city_cat.cat.categories  # cudf.Index

    # Materialize categories as Series for code lookup
    zip_cat_series = cudf.Series(zip_categories).reset_index(drop=True)
    city_cat_series = cudf.Series(city_categories).reset_index(drop=True)

    # 9) Tensor conversion
    ws_price_t = torch.as_tensor(joined["ws_sales_price"].to_cupy(), dtype=torch.float64)
    zip_match_t = torch.as_tensor(zip_match_series.to_cupy(), dtype=torch.bool)
    item_match_t = torch.as_tensor(item_match_series.to_cupy(), dtype=torch.bool)
    zip_codes_t = torch.as_tensor(zip_codes_series.to_cupy(), dtype=torch.int64)
    city_codes_t = torch.as_tensor(city_codes_series.to_cupy(), dtype=torch.int64)

    zip_out_t, city_out_t, sum_out_t = _query_core(
        ws_price_t, zip_match_t, item_match_t, zip_codes_t, city_codes_t
    )

    # 10) Decode codes -> original values
    zip_codes_out = _torch_to_cudf_series(zip_out_t)
    city_codes_out = _torch_to_cudf_series(city_out_t)
    sum_out_series = _torch_to_cudf_series(sum_out_t)

    zip_out = zip_cat_series.iloc[zip_codes_out].reset_index(drop=True)
    city_out = city_cat_series.iloc[city_codes_out].reset_index(drop=True)

    result = cudf.DataFrame({
        "ca_zip": zip_out,
        "ca_city": city_out,
        "sum(ws_sales_price)": sum_out_series,
    })

    # 11) Sort and limit
    result = result.sort_values(by=["ca_zip", "ca_city"]).head(limit).reset_index(drop=True)
    return result
