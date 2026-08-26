import torch
import cudf
import pandas as pd
import numpy as np
from typing import Tuple


def _query_core(
    ss_net_profit: torch.Tensor,
    s_state_id: torch.Tensor,
    s_county_id: torch.Tensor,
    n_states: int,
    n_counties: int,
    top_k_states: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = ss_net_profit.device

    state_sums = torch.zeros(n_states, dtype=torch.float64, device=device)
    state_sums.scatter_add_(0, s_state_id.to(torch.int64), ss_net_profit)

    k = min(top_k_states, n_states)
    keep_state_mask = torch.zeros(n_states, dtype=torch.bool, device=device)
    if k > 0:
        _, top_state_idx = torch.topk(state_sums, k=k, largest=True, sorted=True)
        keep_state_mask[top_state_idx] = True

    row_keep = keep_state_mask[s_state_id.to(torch.int64)]
    sp = ss_net_profit[row_keep]
    sid = s_state_id[row_keep].to(torch.int64)
    cid = s_county_id[row_keep].to(torch.int64)

    composite0 = sid * n_counties + cid
    uniq0, inv0 = torch.unique(composite0, return_inverse=True)
    sums0 = torch.zeros(uniq0.numel(), dtype=torch.float64, device=device)
    sums0.scatter_add_(0, inv0, sp)
    state0 = (uniq0 // n_counties).to(torch.int64)
    county0 = (uniq0 % n_counties).to(torch.int64)
    loch0 = torch.zeros(uniq0.numel(), dtype=torch.int64, device=device)

    uniq1, inv1 = torch.unique(sid, return_inverse=True)
    sums1 = torch.zeros(uniq1.numel(), dtype=torch.float64, device=device)
    sums1.scatter_add_(0, inv1, sp)
    state1 = uniq1.to(torch.int64)
    county1 = torch.full((uniq1.numel(),), n_counties, dtype=torch.int64, device=device)
    loch1 = torch.ones(uniq1.numel(), dtype=torch.int64, device=device)

    sums2 = sp.sum().reshape(1) if sp.numel() > 0 else torch.zeros(1, dtype=torch.float64, device=device)
    state2 = torch.tensor([n_states], dtype=torch.int64, device=device)
    county2 = torch.tensor([n_counties], dtype=torch.int64, device=device)
    loch2 = torch.tensor([2], dtype=torch.int64, device=device)

    all_state = torch.cat([state0, state1, state2])
    all_county = torch.cat([county0, county1, county2])
    all_sum = torch.cat([sums0, sums1, sums2])
    all_loch = torch.cat([loch0, loch1, loch2])

    n_rows = all_sum.numel()
    if n_rows == 0:
        empty_i = torch.empty(0, dtype=torch.int64, device=device)
        empty_f = torch.empty(0, dtype=torch.float64, device=device)
        return empty_i, empty_i, empty_f, empty_i, empty_i

    g_county = (all_county == n_counties).to(torch.int64)
    null_state_sentinel = torch.tensor(n_states, dtype=torch.int64, device=device)
    case_state = torch.where(g_county == 0, all_state, null_state_sentinel)
    part_id = all_loch * (n_states + 1) + case_state

    order1 = torch.argsort(-all_sum, stable=True)
    part_sorted_once = part_id[order1]
    order2 = torch.argsort(part_sorted_once, stable=True)
    final_order = order1[order2]

    sorted_part = part_id[final_order]
    sorted_sum = all_sum[final_order]

    part_change = torch.cat([
        torch.tensor([True], device=device),
        sorted_part[1:] != sorted_part[:-1],
    ])
    part_num = torch.cumsum(part_change.to(torch.int64), dim=0) - 1
    arange_n = torch.arange(n_rows, device=device)
    first_idx_per_part = arange_n[part_change]
    pos_in_part = arange_n - first_idx_per_part[part_num] + 1

    same_as_prev = torch.cat([
        torch.tensor([False], device=device),
        (sorted_part[1:] == sorted_part[:-1]) & (sorted_sum[1:] == sorted_sum[:-1]),
    ])
    rank_seed = torch.where(same_as_prev, torch.zeros_like(pos_in_part), pos_in_part)
    sorted_rank, _ = torch.cummax(rank_seed, dim=0)

    rank_within_parent = torch.empty(n_rows, dtype=torch.int64, device=device)
    rank_within_parent[final_order] = sorted_rank

    return all_state, all_county, all_sum, all_loch, rank_within_parent


def run_query(
    tables: dict[str, cudf.DataFrame],
    month_seq_lo: int = 1200,
    month_seq_hi: int = 1211,
    top_k_states: int = 5,
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q70 - rollup(s_state, s_county) sum(ss_net_profit) with grouping-based
         lochierarchy and rank_within_parent, restricted to top-5 states by net profit.
    Description: Joins store_sales/date_dim/store; filters d_month_seq; restricts to top-K
         states by sum(ss_net_profit); computes ROLLUP aggregates and window rank; LIMIT 100.
    Params:
        month_seq_lo (int): inclusive lower bound for d_month_seq.
        month_seq_hi (int): inclusive upper bound for d_month_seq.
        top_k_states (int): top states to retain (ranking <= 5).
        limit (int): output row limit.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]

    dd = df_date_dim[
        (df_date_dim["d_month_seq"] >= month_seq_lo)
        & (df_date_dim["d_month_seq"] <= month_seq_hi)
    ][["d_date_sk"]]

    ss = df_store_sales[["ss_sold_date_sk", "ss_store_sk", "ss_net_profit"]].dropna(
        subset=["ss_sold_date_sk", "ss_store_sk", "ss_net_profit"]
    )
    ss_dd = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")

    st = df_store[["s_store_sk", "s_state", "s_county"]].dropna(subset=["s_store_sk"])
    joined = ss_dd.merge(st, left_on="ss_store_sk", right_on="s_store_sk")
    joined = joined.dropna(subset=["s_state", "s_county", "ss_net_profit"])

    if len(joined) == 0:
        return cudf.DataFrame({
            "total_sum": cudf.Series([], dtype="float64"),
            "s_state": cudf.Series([], dtype="object"),
            "s_county": cudf.Series([], dtype="object"),
            "lochierarchy": cudf.Series([], dtype="int64"),
            "rank_within_parent": cudf.Series([], dtype="int64"),
        })

    state_codes = joined["s_state"].astype("category")
    state_cats = state_codes.cat.categories
    state_ids = state_codes.cat.codes.astype("int32")

    county_codes = joined["s_county"].astype("category")
    county_cats = county_codes.cat.categories
    county_ids = county_codes.cat.codes.astype("int32")

    n_states = int(len(state_cats))
    n_counties = int(len(county_cats))

    net_profit_series = joined["ss_net_profit"].astype("float64").fillna(0.0)
    ss_net_profit_t = torch.as_tensor(net_profit_series.to_cupy(), dtype=torch.float64)
    s_state_id_t = torch.as_tensor(state_ids.to_cupy(), dtype=torch.int32)
    s_county_id_t = torch.as_tensor(county_ids.to_cupy(), dtype=torch.int32)
    ss_net_profit_t = torch.nan_to_num(ss_net_profit_t, nan=0.0, posinf=0.0, neginf=0.0)

    state_t, county_t, sum_t, loch_t, rank_t = _query_core(
        ss_net_profit_t,
        s_state_id_t,
        s_county_id_t,
        n_states,
        n_counties,
        top_k_states,
    )

    state_arr = state_t.cpu().numpy().tolist()
    county_arr = county_t.cpu().numpy().tolist()
    sum_arr = sum_t.cpu().numpy().tolist()
    loch_arr = loch_t.cpu().numpy().tolist()
    rank_arr = rank_t.cpu().numpy().tolist()

    state_cats_list = list(state_cats.to_pandas())
    county_cats_list = list(county_cats.to_pandas())
    state_strs = [state_cats_list[i] if i < n_states else None for i in state_arr]
    county_strs = [county_cats_list[i] if i < n_counties else None for i in county_arr]

    pdf = pd.DataFrame({
        "total_sum": sum_arr,
        "s_state": state_strs,
        "s_county": county_strs,
        "lochierarchy": loch_arr,
        "rank_within_parent": rank_arr,
    })

    pdf["_case_state"] = [
        s if l == 0 else None
        for s, l in zip(pdf["s_state"].tolist(), pdf["lochierarchy"].tolist())
    ]
    pdf = (
        pdf.sort_values(
            by=["lochierarchy", "_case_state", "rank_within_parent"],
            ascending=[False, True, True],
            na_position="last",
            kind="mergesort",
        )
        .drop(columns=["_case_state"])
        .head(limit)
        .reset_index(drop=True)
    )

    out = cudf.DataFrame()
    out["total_sum"] = cudf.Series(pdf["total_sum"].to_numpy(dtype="float64"))
    out["s_state"] = cudf.Series(pdf["s_state"].tolist(), dtype="object")
    out["s_county"] = cudf.Series(pdf["s_county"].tolist(), dtype="object")
    out["lochierarchy"] = cudf.Series(pdf["lochierarchy"].to_numpy(dtype="int64"))
    out["rank_within_parent"] = cudf.Series(pdf["rank_within_parent"].to_numpy(dtype="int64"))
    return out
