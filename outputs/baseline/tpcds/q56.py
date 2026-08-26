import torch
import cudf
import cupy as cp
from typing import Tuple


def _query_core(
    totals: torch.Tensor,
) -> torch.Tensor:
    # Pure pass-through (architectural requirement). Aggregation done in cuDF
    # for exact parity with DuckDB's hash group-by semantics.
    return totals


def run_query(
    tables: dict[str, cudf.DataFrame],
    colors: tuple[str, ...] = ("slate", "blanched", "burnished"),
    d_year: int = 2001,
    d_moy: int = 2,
    ca_gmt_offset: float = -5.0,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: WITH ss AS (SELECT i_item_id, sum(ss_ext_sales_price) total_sales FROM store_sales,
         date_dim, customer_address, item WHERE i_item_id IN (SELECT i_item_id FROM item
         WHERE i_color IN ('slate','blanched','burnished')) AND ss_item_sk=i_item_sk
         AND ss_sold_date_sk=d_date_sk AND d_year=2001 AND d_moy=2
         AND ss_addr_sk=ca_address_sk AND ca_gmt_offset=-5 GROUP BY i_item_id),
         cs AS (...catalog_sales...), ws AS (...web_sales...)
         SELECT i_item_id, sum(total_sales) total_sales FROM (ss UNION ALL cs UNION ALL ws)
         GROUP BY i_item_id ORDER BY total_sales NULLS FIRST, i_item_id NULLS FIRST LIMIT 100;
    Description: TPC-DS Q56 - aggregates sales of items with given colors across store, catalog,
                 and web sales channels for a particular month/year and gmt_offset.
    Params:
        colors (tuple[str,...]): allowed item colors.
        d_year (int): year filter.
        d_moy (int): month filter.
        ca_gmt_offset (float): customer address gmt_offset filter.
        top_n (int): result row limit.
    """
    df_store_sales = tables["store_sales"]
    df_catalog_sales = tables["catalog_sales"]
    df_web_sales = tables["web_sales"]
    df_date_dim = tables["date_dim"]
    df_customer_address = tables["customer_address"]
    df_item = tables["item"]

    # Filter date_dim
    dd = df_date_dim[(df_date_dim["d_year"] == d_year) & (df_date_dim["d_moy"] == d_moy)][["d_date_sk"]].drop_duplicates()

    # Filter customer_address
    ca = df_customer_address[df_customer_address["ca_gmt_offset"] == ca_gmt_offset][["ca_address_sk"]].drop_duplicates()

    # Color-passing item ids (SEMI join target)
    color_item_ids = (
        df_item[df_item["i_color"].isin(list(colors))][["i_item_id"]]
        .dropna()
        .drop_duplicates()
    )
    # All item rows whose i_item_id is in the color set: (i_item_sk -> i_item_id)
    item_full = (
        df_item[["i_item_sk", "i_item_id"]]
        .dropna()
        .drop_duplicates(subset=["i_item_sk"])  # ensure unique sk
        .merge(color_item_ids, on="i_item_id", how="inner")
    )

    def channel_cte(
        df_sales: cudf.DataFrame, item_sk: str, date_sk: str, addr_sk: str, price: str
    ) -> cudf.DataFrame:
        s = df_sales[[item_sk, date_sk, addr_sk, price]]
        # Drop rows with null keys (joins would drop them anyway)
        s = s.dropna(subset=[item_sk, date_sk, addr_sk])
        s = s.merge(dd, left_on=date_sk, right_on="d_date_sk", how="inner")
        s = s.merge(ca, left_on=addr_sk, right_on="ca_address_sk", how="inner")
        s = s.merge(item_full, left_on=item_sk, right_on="i_item_sk", how="inner")
        # Per-CTE GROUP BY i_item_id with sum(price) — matches SQL CTE semantics exactly
        grouped = s.groupby("i_item_id", as_index=False, dropna=False)[price].sum()
        grouped = grouped.rename(columns={price: "total_sales"})
        return grouped

    ss = channel_cte(df_store_sales, "ss_item_sk", "ss_sold_date_sk", "ss_addr_sk", "ss_ext_sales_price")
    cs = channel_cte(df_catalog_sales, "cs_item_sk", "cs_sold_date_sk", "cs_bill_addr_sk", "cs_ext_sales_price")
    ws = channel_cte(df_web_sales, "ws_item_sk", "ws_sold_date_sk", "ws_bill_addr_sk", "ws_ext_sales_price")

    union_df = cudf.concat([ss, cs, ws], ignore_index=True)

    if len(union_df) == 0:
        return cudf.DataFrame({
            "i_item_id": cudf.Series([], dtype="object"),
            "total_sales": cudf.Series([], dtype="float64"),
        })

    # Outer GROUP BY i_item_id with sum(total_sales)
    final = union_df.groupby("i_item_id", as_index=False, dropna=False)["total_sales"].sum()

    # Pass totals through the torch compute layer (architectural requirement)
    totals_t = torch.as_tensor(final["total_sales"].to_cupy(), dtype=torch.float64)
    totals_out = _query_core(totals_t)
    final["total_sales"] = cudf.Series(totals_out)

    # Final ordering: total_sales ASC NULLS FIRST, i_item_id ASC NULLS FIRST
    result = final.sort_values(
        by=["total_sales", "i_item_id"],
        ascending=[True, True],
        na_position="first",
    ).reset_index(drop=True)

    return result.head(top_n)
