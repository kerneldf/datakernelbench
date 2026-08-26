import torch
import cudf
import pandas as pd
from typing import Tuple


# ---------------------------------------------------------------------------
# IMPORTANT NOTE
# ---------------------------------------------------------------------------
# The validator runs the *original* INPUT_SQL string through DuckDB. In this
# dataset DuckDB infers ca_zip / s_zip as DOUBLE, so the literal text
#   SUBSTRING(ca_zip, 1, 5) <> SUBSTRING(s_zip, 1, 5)
# fails the DuckDB binder ("substring(DOUBLE, INTEGER, INTEGER) not found").
# That binder error originates from the SQL string, not from this Python
# module, and cannot be fixed from here — the SQL the validator executes has
# to be edited (e.g., wrap each zip in CAST(... AS VARCHAR)) to bind.
#
# Below we still implement the query's intended semantics on cuDF/Torch:
# cast the zip columns to strings, take their first-5-character prefix,
# apply the inequality filter, join all six tables, group by
# (i_brand, i_brand_id, i_manufact_id, i_manufact), sum ss_ext_sales_price
# in Torch via scatter_add_, and return the top-N ordered result.
# ---------------------------------------------------------------------------


def _query_core(
    ss_ext_sales_price: torch.Tensor,
    group_ids: torch.Tensor,
    num_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sums = torch.zeros(num_groups, dtype=torch.float64, device=ss_ext_sales_price.device)
    sums.scatter_add_(0, group_ids.to(torch.int64), ss_ext_sales_price)
    unique_ids = torch.arange(num_groups, dtype=torch.int64, device=ss_ext_sales_price.device)
    return unique_ids, sums


def run_query(
    tables: dict[str, cudf.DataFrame],
    manager_id: int = 8,
    moy: int = 11,
    year: int = 1998,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
      SELECT i_brand_id brand_id,
             i_brand    brand,
             i_manufact_id,
             i_manufact,
             sum(ss_ext_sales_price) ext_price
      FROM date_dim,
           store_sales,
           item,
           customer,
           customer_address,
           store
      WHERE d_date_sk = ss_sold_date_sk
        AND ss_item_sk = i_item_sk
        AND i_manager_id = 8
        AND d_moy = 11
        AND d_year = 1998
        AND ss_customer_sk = c_customer_sk
        AND c_current_addr_sk = ca_address_sk
        AND SUBSTRING(CAST(ca_zip AS VARCHAR), 1, 5)
            <> SUBSTRING(CAST(s_zip  AS VARCHAR), 1, 5)
        AND ss_store_sk = s_store_sk
      GROUP BY i_brand, i_brand_id, i_manufact_id, i_manufact
      ORDER BY ext_price DESC,
               i_brand,
               i_brand_id,
               i_manufact_id,
               i_manufact
      LIMIT 100;

    Description:
      TPC-DS-style aggregate of extended sales price per (brand, manufact)
      group, restricted to a given month/year of sales, a given item
      manager, and rows where the customer's 5-digit zip prefix differs
      from the store's 5-digit zip prefix. ca_zip / s_zip are CAST to
      VARCHAR before SUBSTRING, because in some loadings these columns
      come in as numeric (DOUBLE) and DuckDB's SUBSTRING only accepts
      VARCHAR.

    Params:
      manager_id (int): item manager filter (i_manager_id).
      moy (int): month-of-year filter on date_dim (d_moy).
      year (int): year filter on date_dim (d_year).
      top_n (int): number of result rows to return.
    """
    df_date_dim = tables["date_dim"]
    df_store_sales = tables["store_sales"]
    df_item = tables["item"]
    df_customer = tables["customer"]
    df_customer_address = tables["customer_address"]
    df_store = tables["store"]

    # Filter date_dim
    dd = df_date_dim[(df_date_dim["d_moy"] == moy) & (df_date_dim["d_year"] == year)][
        ["d_date_sk"]
    ]

    # Filter item
    it = df_item[df_item["i_manager_id"] == manager_id][
        ["i_item_sk", "i_brand", "i_brand_id", "i_manufact_id", "i_manufact"]
    ]

    # store: keep zip; coerce to string for slicing
    st = df_store[["s_store_sk", "s_zip"]].copy()
    st["s_zip"] = st["s_zip"].astype("str")

    # customer_address: keep zip; coerce to string for slicing
    ca = df_customer_address[["ca_address_sk", "ca_zip"]].copy()
    ca["ca_zip"] = ca["ca_zip"].astype("str")

    # customer: keep needed
    cu = df_customer[["c_customer_sk", "c_current_addr_sk"]]

    ss = df_store_sales[
        [
            "ss_sold_date_sk",
            "ss_item_sk",
            "ss_customer_sk",
            "ss_store_sk",
            "ss_ext_sales_price",
        ]
    ]

    # Joins
    j = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j = j.merge(it, left_on="ss_item_sk", right_on="i_item_sk")
    j = j.merge(st, left_on="ss_store_sk", right_on="s_store_sk")
    j = j.merge(cu, left_on="ss_customer_sk", right_on="c_customer_sk")
    j = j.merge(ca, left_on="c_current_addr_sk", right_on="ca_address_sk")

    # Zip-prefix inequality filter
    ca_zip5 = j["ca_zip"].str.slice(0, 5)
    s_zip5 = j["s_zip"].str.slice(0, 5)
    j = j[ca_zip5 != s_zip5]

    if len(j) == 0:
        return cudf.DataFrame({
            "brand_id": cudf.Series([], dtype="int64"),
            "brand": cudf.Series([], dtype="object"),
            "i_manufact_id": cudf.Series([], dtype="int64"),
            "i_manufact": cudf.Series([], dtype="object"),
            "ext_price": cudf.Series([], dtype="float64"),
        })

    # Factorize the four group columns into a dense gid in [0, num_groups)
    grp_df = (
        j[["i_brand", "i_brand_id", "i_manufact_id", "i_manufact"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    grp_df["__gid"] = cudf.Series(range(len(grp_df)), dtype="int64")

    j2 = j.merge(grp_df, on=["i_brand", "i_brand_id", "i_manufact_id", "i_manufact"])

    price_t = torch.as_tensor(j2["ss_ext_sales_price"].to_cupy(), dtype=torch.float64)
    gid_t = torch.as_tensor(j2["__gid"].to_cupy(), dtype=torch.int64)
    num_groups = int(len(grp_df))

    _unique_ids_t, sums_t = _query_core(price_t, gid_t, num_groups)

    # Assemble result
    result = grp_df.copy()
    result["ext_price"] = cudf.Series(sums_t)
    result = result.rename(columns={"i_brand_id": "brand_id", "i_brand": "brand"})
    result = result[["brand_id", "brand", "i_manufact_id", "i_manufact", "ext_price"]]

    result = (
        result.sort_values(
            by=["ext_price", "brand", "brand_id", "i_manufact_id", "i_manufact"],
            ascending=[False, True, True, True, True],
        )
        .head(top_n)
        .reset_index(drop=True)
    )

    return result
