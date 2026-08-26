import torch
import cudf
import cupy


def _query_core(
    ss_quantity: torch.Tensor,
    sr_return_quantity: torch.Tensor,
    cs_quantity: torch.Tensor,
    group_ids: torch.Tensor,
    num_groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ss_sum = torch.zeros(num_groups, dtype=torch.int64, device=ss_quantity.device)
    sr_sum = torch.zeros(num_groups, dtype=torch.int64, device=ss_quantity.device)
    cs_sum = torch.zeros(num_groups, dtype=torch.int64, device=ss_quantity.device)
    ss_sum.scatter_add_(0, group_ids, ss_quantity.to(torch.int64))
    sr_sum.scatter_add_(0, group_ids, sr_return_quantity.to(torch.int64))
    cs_sum.scatter_add_(0, group_ids, cs_quantity.to(torch.int64))
    return ss_sum, sr_sum, cs_sum


def run_query(
    tables: dict[str, cudf.DataFrame],
    d1_moy: int = 9,
    d1_year: int = 1999,
    d2_moy_lo: int = 9,
    d2_moy_hi: int = 12,
    d2_year: int = 1999,
    d3_year_lo: int = 1999,
    d3_year_hi: int = 2001,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, i_item_desc, s_store_id, s_store_name,
                sum(ss_quantity) AS store_sales_quantity,
                sum(sr_return_quantity) AS store_returns_quantity,
                sum(cs_quantity) AS catalog_sales_quantity
         FROM store_sales, store_returns, catalog_sales,
              date_dim d1, date_dim d2, date_dim d3, store, item
         WHERE d1.d_moy=9 AND d1.d_year=1999 AND d1.d_date_sk=ss_sold_date_sk
           AND i_item_sk=ss_item_sk AND s_store_sk=ss_store_sk
           AND ss_customer_sk=sr_customer_sk AND ss_item_sk=sr_item_sk
           AND ss_ticket_number=sr_ticket_number
           AND sr_returned_date_sk=d2.d_date_sk
           AND d2.d_moy BETWEEN 9 AND 12 AND d2.d_year=1999
           AND sr_customer_sk=cs_bill_customer_sk
           AND sr_item_sk=cs_item_sk
           AND cs_sold_date_sk=d3.d_date_sk
           AND d3.d_year IN (1999,2000,2001)
         GROUP BY i_item_id, i_item_desc, s_store_id, s_store_name
         ORDER BY i_item_id, i_item_desc, s_store_id, s_store_name LIMIT 100;
    Description: TPC-DS Q29 - Sales/return/catalog quantities aggregated by item and store.
    Params: date filters and top_n limit.
    """
    df_store_sales = tables["store_sales"]
    df_store_returns = tables["store_returns"]
    df_catalog_sales = tables["catalog_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_item = tables["item"]

    d1 = df_date_dim[(df_date_dim["d_moy"] == d1_moy) & (df_date_dim["d_year"] == d1_year)][["d_date_sk"]]
    d1 = d1.rename(columns={"d_date_sk": "d1_date_sk"})

    d2 = df_date_dim[
        (df_date_dim["d_moy"] >= d2_moy_lo)
        & (df_date_dim["d_moy"] <= d2_moy_hi)
        & (df_date_dim["d_year"] == d2_year)
    ][["d_date_sk"]]
    d2 = d2.rename(columns={"d_date_sk": "d2_date_sk"})

    d3 = df_date_dim[
        (df_date_dim["d_year"] >= d3_year_lo) & (df_date_dim["d_year"] <= d3_year_hi)
    ][["d_date_sk"]]
    d3 = d3.rename(columns={"d_date_sk": "d3_date_sk"})

    ss = df_store_sales[
        [
            "ss_sold_date_sk",
            "ss_item_sk",
            "ss_store_sk",
            "ss_customer_sk",
            "ss_ticket_number",
            "ss_quantity",
        ]
    ].merge(d1, left_on="ss_sold_date_sk", right_on="d1_date_sk")

    sr = df_store_returns[
        [
            "sr_customer_sk",
            "sr_item_sk",
            "sr_ticket_number",
            "sr_returned_date_sk",
            "sr_return_quantity",
        ]
    ].merge(d2, left_on="sr_returned_date_sk", right_on="d2_date_sk")

    ss_sr = ss.merge(
        sr,
        left_on=["ss_item_sk", "ss_customer_sk", "ss_ticket_number"],
        right_on=["sr_item_sk", "sr_customer_sk", "sr_ticket_number"],
    )

    cs = df_catalog_sales[
        ["cs_bill_customer_sk", "cs_item_sk", "cs_sold_date_sk", "cs_quantity"]
    ].merge(d3, left_on="cs_sold_date_sk", right_on="d3_date_sk")

    joined = ss_sr.merge(
        cs,
        left_on=["sr_item_sk", "sr_customer_sk"],
        right_on=["cs_item_sk", "cs_bill_customer_sk"],
    )

    joined = joined.merge(
        df_store[["s_store_sk", "s_store_id", "s_store_name"]],
        left_on="ss_store_sk",
        right_on="s_store_sk",
    )

    joined = joined.merge(
        df_item[["i_item_sk", "i_item_id", "i_item_desc"]],
        left_on="ss_item_sk",
        right_on="i_item_sk",
    )

    grouped = (
        joined[
            [
                "i_item_id",
                "i_item_desc",
                "s_store_id",
                "s_store_name",
                "ss_quantity",
                "sr_return_quantity",
                "cs_quantity",
            ]
        ]
        .groupby(["i_item_id", "i_item_desc", "s_store_id", "s_store_name"], as_index=False)
        .agg({"ss_quantity": "sum", "sr_return_quantity": "sum", "cs_quantity": "sum"})
    )

    unique_keys = grouped[["i_item_id", "i_item_desc", "s_store_id", "s_store_name"]].reset_index(drop=True)
    unique_keys["__gid"] = cudf.Series(cupy.arange(len(unique_keys), dtype="int64"))

    tagged = joined.merge(unique_keys, on=["i_item_id", "i_item_desc", "s_store_id", "s_store_name"])

    group_ids_t = torch.as_tensor(tagged["__gid"].to_cupy(), dtype=torch.int64)
    ss_q_t = torch.as_tensor(tagged["ss_quantity"].to_cupy(), dtype=torch.int64)
    sr_q_t = torch.as_tensor(tagged["sr_return_quantity"].to_cupy(), dtype=torch.int64)
    cs_q_t = torch.as_tensor(tagged["cs_quantity"].to_cupy(), dtype=torch.int64)

    ss_sum_t, sr_sum_t, cs_sum_t = _query_core(
        ss_q_t, sr_q_t, cs_q_t, group_ids_t, len(unique_keys)
    )

    result = cudf.DataFrame(
        {
            "i_item_id": unique_keys["i_item_id"],
            "i_item_desc": unique_keys["i_item_desc"],
            "s_store_id": unique_keys["s_store_id"],
            "s_store_name": unique_keys["s_store_name"],
            "store_sales_quantity": cudf.Series(cupy.asarray(ss_sum_t)),
            "store_returns_quantity": cudf.Series(cupy.asarray(sr_sum_t)),
            "catalog_sales_quantity": cudf.Series(cupy.asarray(cs_sum_t)),
        }
    )

    result = (
        result.sort_values(by=["i_item_id", "i_item_desc", "s_store_id", "s_store_name"])
        .head(top_n)
        .reset_index(drop=True)
    )

    return result
