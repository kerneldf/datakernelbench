import torch
import cudf
import pandas as pd

def _query_core(
    state_codes: torch.Tensor,
    limit: int,
    min_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    unique_codes, counts = torch.unique(state_codes, return_counts=True)
    keep = counts >= min_count
    unique_codes = unique_codes[keep]
    counts = counts[keep]
    # Sort by state asc (stable), then by cnt asc (stable) -> primary cnt, secondary state
    state_sort_idx = torch.argsort(unique_codes, stable=True)
    unique_codes = unique_codes[state_sort_idx]
    counts = counts[state_sort_idx]
    cnt_sort_idx = torch.argsort(counts, stable=True)
    unique_codes = unique_codes[cnt_sort_idx]
    counts = counts[cnt_sort_idx]
    if unique_codes.shape[0] > limit:
        unique_codes = unique_codes[:limit]
        counts = counts[:limit]
    return unique_codes, counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    year_val: int = 2001,
    moy_val: int = 1,
    price_multiplier: float = 1.2,
    min_count: int = 10,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT a.ca_state state, count(*) cnt FROM customer_address a, customer c, store_sales s, date_dim d, item i
         WHERE a.ca_address_sk = c.c_current_addr_sk AND c.c_customer_sk = s.ss_customer_sk
           AND s.ss_sold_date_sk = d.d_date_sk AND s.ss_item_sk = i.i_item_sk
           AND d.d_month_seq = (SELECT DISTINCT d_month_seq FROM date_dim WHERE d_year=2001 AND d_moy=1)
           AND i.i_current_price > 1.2 * (SELECT avg(j.i_current_price) FROM item j WHERE j.i_category = i.i_category)
         GROUP BY a.ca_state HAVING count(*) >= 10 ORDER BY cnt NULLS FIRST, a.ca_state NULLS FIRST LIMIT 100;
    Description: TPC-DS Q6.
    Params:
      year_val, moy_val, price_multiplier, min_count, top_n.
    """
    df_customer_address = tables["customer_address"]
    df_customer = tables["customer"]
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_item = tables["item"]

    # Subquery 1: distinct d_month_seq for d_year=year_val AND d_moy=moy_val
    sub1 = df_date_dim[(df_date_dim["d_year"] == year_val) & (df_date_dim["d_moy"] == moy_val)]
    target_month_seqs = sub1["d_month_seq"].unique()

    # Subquery 2: avg(i_current_price) per i_category
    cat_avg = (
        df_item[["i_category", "i_current_price"]]
        .groupby("i_category", as_index=False)
        .agg({"i_current_price": "mean"})
        .rename(columns={"i_current_price": "avg_price"})
    )

    item_with_avg = df_item.merge(cat_avg, on="i_category", how="inner")
    item_filtered = item_with_avg[
        item_with_avg["i_current_price"].astype("float64")
        > price_multiplier * item_with_avg["avg_price"].astype("float64")
    ][["i_item_sk"]]

    date_filtered = df_date_dim[df_date_dim["d_month_seq"].isin(target_month_seqs)][["d_date_sk"]]

    ss = df_store_sales[["ss_customer_sk", "ss_sold_date_sk", "ss_item_sk"]]
    ss = ss.merge(date_filtered, left_on="ss_sold_date_sk", right_on="d_date_sk", how="inner")
    ss = ss.merge(item_filtered, left_on="ss_item_sk", right_on="i_item_sk", how="inner")
    ss = ss.merge(
        df_customer[["c_customer_sk", "c_current_addr_sk"]],
        left_on="ss_customer_sk", right_on="c_customer_sk", how="inner"
    )
    ss = ss.merge(
        df_customer_address[["ca_address_sk", "ca_state"]],
        left_on="c_current_addr_sk", right_on="ca_address_sk", how="inner"
    )

    # Drop nulls in ca_state (SQL GROUP BY includes NULL group, but it's not in expected result with HAVING)
    # Actually keep NULLs but factorize without merging into "" group.
    state_series = ss["ca_state"]
    # Use cudf's factorize behavior; keep nulls separate
    state_cat = state_series.astype("category")
    state_codes_series = state_cat.cat.codes.astype("int32")  # nulls -> -1
    state_categories = state_cat.cat.categories.to_pandas().tolist()

    state_codes_t = torch.as_tensor(state_codes_series.to_cupy(), dtype=torch.int32)

    codes_out, counts_out = _query_core(state_codes_t, int(top_n), int(min_count))

    codes_cpu = codes_out.cpu().tolist()
    counts_cpu = counts_out.cpu().tolist()

    states_out = []
    final_counts = []
    for c, cnt in zip(codes_cpu, counts_cpu):
        if c < 0:
            states_out.append(None)
        else:
            states_out.append(state_categories[c])
        final_counts.append(cnt)

    return cudf.DataFrame({
        "state": cudf.Series(states_out, dtype="object"),
        "cnt": cudf.Series(final_counts, dtype="int64"),
    })
