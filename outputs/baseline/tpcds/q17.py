import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    ss_quantity: torch.Tensor,
    sr_return_quantity: torch.Tensor,
    cs_quantity: torch.Tensor,
    group_ids: torch.Tensor,
    num_groups: int,
) -> Tuple[torch.Tensor, ...]:
    def agg(values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v = values.to(torch.float64)
        counts = torch.zeros(num_groups, dtype=torch.float64, device=values.device)
        sums = torch.zeros(num_groups, dtype=torch.float64, device=values.device)
        sumsq = torch.zeros(num_groups, dtype=torch.float64, device=values.device)
        ones = torch.ones_like(v)
        counts.scatter_add_(0, group_ids, ones)
        sums.scatter_add_(0, group_ids, v)
        sumsq.scatter_add_(0, group_ids, v * v)
        avg = sums / counts
        denom = counts - 1.0
        var_num = sumsq - (sums * sums) / counts
        var = torch.where(denom > 0, var_num / denom, torch.full_like(var_num, float("nan")))
        var = torch.where(var < 0, torch.zeros_like(var), var)
        std = torch.sqrt(var)
        return counts, avg, std

    ss_count, ss_avg, ss_std = agg(ss_quantity)
    sr_count, sr_avg, sr_std = agg(sr_return_quantity)
    cs_count, cs_avg, cs_std = agg(cs_quantity)

    ss_cov = ss_std / ss_avg
    sr_cov = sr_std / sr_avg
    cs_cov = cs_std / cs_avg

    return (
        ss_count, ss_avg, ss_std, ss_cov,
        sr_count, sr_avg, sr_std, sr_cov,
        cs_count, cs_avg, cs_std, cs_cov,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    d1_quarter: str = "2001Q1",
    d2_quarters: tuple = ("2001Q1", "2001Q2", "2001Q3"),
    d3_quarters: tuple = ("2001Q1", "2001Q2", "2001Q3"),
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, i_item_desc, s_state,
                count(ss_quantity), avg(ss_quantity), stddev_samp(ss_quantity),
                stddev_samp(ss_quantity)/avg(ss_quantity),
                count(sr_return_quantity), avg(sr_return_quantity),
                stddev_samp(sr_return_quantity), stddev_samp/avg,
                count(cs_quantity), avg(cs_quantity), stddev_samp(cs_quantity),
                stddev_samp/avg
         FROM store_sales, store_returns, catalog_sales,
              date_dim d1, date_dim d2, date_dim d3, store, item
         WHERE d1.d_quarter_name='2001Q1' AND d1.d_date_sk=ss_sold_date_sk
           AND i_item_sk=ss_item_sk AND s_store_sk=ss_store_sk
           AND ss_customer_sk=sr_customer_sk AND ss_item_sk=sr_item_sk
           AND ss_ticket_number=sr_ticket_number
           AND sr_returned_date_sk=d2.d_date_sk
           AND d2.d_quarter_name IN ('2001Q1','2001Q2','2001Q3')
           AND sr_customer_sk=cs_bill_customer_sk AND sr_item_sk=cs_item_sk
           AND cs_sold_date_sk=d3.d_date_sk
           AND d3.d_quarter_name IN ('2001Q1','2001Q2','2001Q3')
         GROUP BY i_item_id, i_item_desc, s_state
         ORDER BY i_item_id, i_item_desc, s_state LIMIT 100;
    Description: TPC-DS style multi-join with grouped count/avg/stddev_samp/cov per (item, state).
    Params:
        d1_quarter (str): quarter literal for d1 filter.
        d2_quarters (tuple): allowed quarters for d2 filter.
        d3_quarters (tuple): allowed quarters for d3 filter.
        limit (int): TOP-N row limit.
    """
    df_ss = tables["store_sales"]
    df_sr = tables["store_returns"]
    df_cs = tables["catalog_sales"]
    df_dd = tables["date_dim"]
    df_store = tables["store"]
    df_item = tables["item"]

    d1 = df_dd[df_dd["d_quarter_name"] == d1_quarter][["d_date_sk"]]
    d2 = df_dd[df_dd["d_quarter_name"].isin(list(d2_quarters))][["d_date_sk"]]
    d3 = df_dd[df_dd["d_quarter_name"].isin(list(d3_quarters))][["d_date_sk"]]

    ss = df_ss[[
        "ss_sold_date_sk", "ss_item_sk", "ss_store_sk",
        "ss_customer_sk", "ss_ticket_number", "ss_quantity",
    ]].merge(d1, left_on="ss_sold_date_sk", right_on="d_date_sk", how="inner")
    ss = ss.drop(columns=["ss_sold_date_sk", "d_date_sk"])

    sr = df_sr[[
        "sr_customer_sk", "sr_item_sk", "sr_ticket_number",
        "sr_returned_date_sk", "sr_return_quantity",
    ]]
    j = ss.merge(
        sr,
        left_on=["ss_item_sk", "ss_customer_sk", "ss_ticket_number"],
        right_on=["sr_item_sk", "sr_customer_sk", "sr_ticket_number"],
        how="inner",
    )

    j = j.merge(d2, left_on="sr_returned_date_sk", right_on="d_date_sk", how="inner")
    j = j.drop(columns=["sr_returned_date_sk", "d_date_sk"])

    cs = df_cs[["cs_bill_customer_sk", "cs_item_sk", "cs_sold_date_sk", "cs_quantity"]]
    j = j.merge(
        cs,
        left_on=["sr_item_sk", "sr_customer_sk"],
        right_on=["cs_item_sk", "cs_bill_customer_sk"],
        how="inner",
    )

    j = j.merge(d3, left_on="cs_sold_date_sk", right_on="d_date_sk", how="inner")
    j = j.drop(columns=["cs_sold_date_sk", "d_date_sk"])

    item = df_item[["i_item_sk", "i_item_id", "i_item_desc"]]
    j = j.merge(item, left_on="ss_item_sk", right_on="i_item_sk", how="inner")

    store = df_store[["s_store_sk", "s_state"]]
    j = j.merge(store, left_on="ss_store_sk", right_on="s_store_sk", how="inner")

    empty_cols = {
        "i_item_id": "object",
        "i_item_desc": "object",
        "s_state": "object",
        "store_sales_quantitycount": "int64",
        "store_sales_quantityave": "float64",
        "store_sales_quantitystdev": "float64",
        "store_sales_quantitycov": "float64",
        "store_returns_quantitycount": "int64",
        "store_returns_quantityave": "float64",
        "store_returns_quantitystdev": "float64",
        "store_returns_quantitycov": "float64",
        "catalog_sales_quantitycount": "int64",
        "catalog_sales_quantityave": "float64",
        "catalog_sales_quantitystdev": "float64",
        "catalog_sales_quantitycov": "float64",
    }

    if len(j) == 0:
        return cudf.DataFrame({k: cudf.Series([], dtype=v) for k, v in empty_cols.items()})

    group_df = j[["i_item_id", "i_item_desc", "s_state"]].reset_index(drop=True)
    group_df["_row"] = cudf.RangeIndex(len(group_df))
    grouped = group_df.groupby(
        ["i_item_id", "i_item_desc", "s_state"], dropna=False, sort=True
    )
    group_codes = grouped.ngroup()
    # Align codes back to original row order
    group_codes = group_codes.sort_index()

    unique_keys = (
        grouped.size()
        .reset_index()[["i_item_id", "i_item_desc", "s_state"]]
        .reset_index(drop=True)
    )
    num_groups = len(unique_keys)

    group_ids_t = torch.as_tensor(group_codes.to_cupy(), dtype=torch.int64)
    ss_q_t = torch.as_tensor(j["ss_quantity"].reset_index(drop=True).to_cupy(), dtype=torch.float64)
    sr_q_t = torch.as_tensor(j["sr_return_quantity"].reset_index(drop=True).to_cupy(), dtype=torch.float64)
    cs_q_t = torch.as_tensor(j["cs_quantity"].reset_index(drop=True).to_cupy(), dtype=torch.float64)

    (
        ss_count, ss_avg, ss_std, ss_cov,
        sr_count, sr_avg, sr_std, sr_cov,
        cs_count, cs_avg, cs_std, cs_cov,
    ) = _query_core(ss_q_t, sr_q_t, cs_q_t, group_ids_t, num_groups)

    out = cudf.DataFrame({
        "i_item_id": unique_keys["i_item_id"],
        "i_item_desc": unique_keys["i_item_desc"],
        "s_state": unique_keys["s_state"],
        "store_sales_quantitycount": cudf.Series(ss_count.to(torch.int64)),
        "store_sales_quantityave": cudf.Series(ss_avg),
        "store_sales_quantitystdev": cudf.Series(ss_std),
        "store_sales_quantitycov": cudf.Series(ss_cov),
        "store_returns_quantitycount": cudf.Series(sr_count.to(torch.int64)),
        "store_returns_quantityave": cudf.Series(sr_avg),
        "store_returns_quantitystdev": cudf.Series(sr_std),
        "store_returns_quantitycov": cudf.Series(sr_cov),
        "catalog_sales_quantitycount": cudf.Series(cs_count.to(torch.int64)),
        "catalog_sales_quantityave": cudf.Series(cs_avg),
        "catalog_sales_quantitystdev": cudf.Series(cs_std),
        "catalog_sales_quantitycov": cudf.Series(cs_cov),
    })

    out = out.sort_values(
        by=["i_item_id", "i_item_desc", "s_state"],
        ascending=[True, True, True],
        na_position="first",
    ).reset_index(drop=True)

    if limit is not None and len(out) > limit:
        out = out.iloc[:limit].reset_index(drop=True)

    return out
