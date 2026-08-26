import torch
import cudf


def _rank_topn(
    vals: torch.Tensor,
    items: torch.Tensor,
    descending: bool,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = vals.device
    n = vals.numel()
    if n == 0:
        empty_i64 = torch.empty(0, dtype=torch.int64, device=device)
        return empty_i64, empty_i64
    sort_vals = -vals if descending else vals
    sorted_vals, sorted_idx = torch.sort(sort_vals)
    first = torch.ones(1, dtype=torch.bool, device=device)
    diffs = torch.cat([first, sorted_vals[1:] != sorted_vals[:-1]])
    positions = torch.arange(n, device=device, dtype=torch.int64)
    zeros = torch.zeros(n, dtype=torch.int64, device=device)
    group_starts = torch.where(diffs, positions, zeros)
    ranks = torch.cummax(group_starts, dim=0).values + 1
    sorted_items = items[sorted_idx]
    mask = ranks <= top_n
    return ranks[mask], sorted_items[mask]


def _query_core(
    ss_item_sk: torch.Tensor,
    ss_net_profit: torch.Tensor,
    addr_isnull: torch.Tensor,
    top_n: int,
    threshold_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = ss_item_sk.device

    # Scalar subquery: avg(ss_net_profit) where ss_addr_sk IS NULL (and ss_store_sk=4 already filtered)
    sub_profits = ss_net_profit[addr_isnull]
    sub_valid = ~torch.isnan(sub_profits)
    sub_profits_valid = sub_profits[sub_valid]
    if sub_profits_valid.numel() == 0:
        threshold = torch.tensor(float("inf"), dtype=torch.float64, device=device)
    else:
        threshold = threshold_factor * sub_profits_valid.mean()

    # Group by ss_item_sk: avg(ss_net_profit)
    unique_items, inverse = torch.unique(ss_item_sk, return_inverse=True)
    n_groups = unique_items.numel()
    sums = torch.zeros(n_groups, dtype=torch.float64, device=device)
    counts = torch.zeros(n_groups, dtype=torch.int64, device=device)

    valid = ~torch.isnan(ss_net_profit)
    inv_valid = inverse[valid]
    profit_valid = ss_net_profit[valid]
    sums.scatter_add_(0, inv_valid, profit_valid)
    ones_valid = torch.ones(inv_valid.numel(), dtype=torch.int64, device=device)
    counts.scatter_add_(0, inv_valid, ones_valid)

    nonzero = counts > 0
    safe_counts = torch.where(nonzero, counts, torch.ones_like(counts))
    avgs = sums / safe_counts.to(torch.float64)
    avgs = torch.where(nonzero, avgs, torch.full_like(avgs, float("nan")))

    # HAVING avg(ss_net_profit) > 0.9 * subquery
    mask = nonzero & (avgs > threshold)
    f_items = unique_items[mask]
    f_avgs = avgs[mask]

    rnk_asc, item_asc = _rank_topn(f_avgs, f_items, False, top_n)
    rnk_desc, item_desc = _rank_topn(f_avgs, f_items, True, top_n)
    return rnk_asc, item_asc, rnk_desc, item_desc


def run_query(
    tables: dict[str, cudf.DataFrame],
    ss_store_sk_val: int = 4,
    top_n: int = 10,
    threshold_factor: float = 0.9,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q44 - Best/worst performing items at a given store, ranked by avg net profit.
    Description: Computes per-item average net profit at store_sk=4, filters items whose
                 average exceeds 0.9 * (avg net profit for the same store with NULL addr),
                 then ranks ascending and descending. Joins ranks 1..10 from each side on rnk
                 and looks up product names.
    Params:
        ss_store_sk_val (int): store filter literal (default 4).
        top_n (int): rank cutoff (rnk < 11 -> top 10).
        threshold_factor (float): factor applied to subquery avg (0.9).
        limit (int): final LIMIT.
    """
    df_ss = tables["store_sales"]
    df_item = tables["item"]

    # Filter store_sales to ss_store_sk = ss_store_sk_val and non-null ss_item_sk
    ss_filt = df_ss[
        (df_ss["ss_store_sk"] == ss_store_sk_val) & df_ss["ss_item_sk"].notna()
    ]

    item_sk_t = torch.as_tensor(
        ss_filt["ss_item_sk"].astype("int64").to_cupy(), dtype=torch.int64
    )
    profit_t = torch.as_tensor(
        ss_filt["ss_net_profit"].astype("float64").fillna(float("nan")).to_cupy(),
        dtype=torch.float64,
    )
    addr_isnull_series = ss_filt["ss_addr_sk"].isna()
    addr_isnull_t = torch.as_tensor(addr_isnull_series.to_cupy(), dtype=torch.bool)

    rnk_asc_t, item_asc_t, rnk_desc_t, item_desc_t = _query_core(
        item_sk_t, profit_t, addr_isnull_t, int(top_n), float(threshold_factor)
    )

    asc_df = cudf.DataFrame(
        {
            "rnk": cudf.Series(rnk_asc_t).astype("int64"),
            "item_sk": cudf.Series(item_asc_t).astype("int64"),
        }
    )
    desc_df = cudf.DataFrame(
        {
            "rnk": cudf.Series(rnk_desc_t).astype("int64"),
            "item_sk": cudf.Series(item_desc_t).astype("int64"),
        }
    )

    item_df = df_item[["i_item_sk", "i_product_name"]]

    asc_named = asc_df.merge(item_df, left_on="item_sk", right_on="i_item_sk")
    asc_named = asc_named.rename(columns={"i_product_name": "best_performing"})[
        ["rnk", "best_performing"]
    ]

    desc_named = desc_df.merge(item_df, left_on="item_sk", right_on="i_item_sk")
    desc_named = desc_named.rename(columns={"i_product_name": "worst_performing"})[
        ["rnk", "worst_performing"]
    ]

    result = asc_named.merge(desc_named, on="rnk")
    result = result.sort_values("rnk").head(limit).reset_index(drop=True)
    return result[["rnk", "best_performing", "worst_performing"]]
