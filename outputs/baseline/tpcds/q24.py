import torch
import cudf
import cupy as cp
from typing import Tuple


def _query_core(
    netpaid: torch.Tensor,
    group_ids_full: torch.Tensor,  # group id over all 10-key groups (for CTE aggregation)
    color_is_peach: torch.Tensor,
    final_group_ids: torch.Tensor,  # group id over (c_last_name, c_first_name, s_store_name)
    n_full_groups: int,
    n_final_groups: int,
    threshold_factor: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Step 1: aggregate netpaid into the full 10-key groups (CTE ssales)
    cte_netpaid = torch.zeros(n_full_groups, dtype=torch.float64, device=netpaid.device)
    cte_netpaid.scatter_add_(0, group_ids_full, netpaid)

    # Step 2: avg(netpaid) over CTE rows
    avg_netpaid = cte_netpaid.mean()
    threshold = threshold_factor * avg_netpaid

    # Step 3: filter peach rows; sum netpaid per (c_last_name, c_first_name, s_store_name)
    # color_is_peach is per-CTE-row, aligned with cte_netpaid via final_group_ids mapping.
    # Here final_group_ids is per-CTE-row giving its final group bucket.
    paid = torch.zeros(n_final_groups, dtype=torch.float64, device=netpaid.device)
    masked_vals = torch.where(color_is_peach, cte_netpaid, torch.zeros_like(cte_netpaid))
    paid.scatter_add_(0, final_group_ids, masked_vals)

    # Also need to know which final groups had any peach contribution
    # (Groups with no peach rows shouldn't appear.) We track presence.
    presence = torch.zeros(n_final_groups, dtype=torch.bool, device=netpaid.device)
    presence.scatter_(0, final_group_ids[color_is_peach], torch.ones(int(color_is_peach.sum().item()), dtype=torch.bool, device=netpaid.device))

    keep_mask = presence & (paid > threshold)
    final_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
    return final_idx, paid[final_idx]


def run_query(
    tables: dict[str, cudf.DataFrame],
    market_id: int = 8,
    color_val: str = "peach",
    threshold_factor: float = 0.05,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q24 (variant) - WITH ssales AS (...) SELECT c_last_name, c_first_name, s_store_name, sum(netpaid) paid
         FROM ssales WHERE i_color='peach' GROUP BY c_last_name, c_first_name, s_store_name
         HAVING sum(netpaid) > (SELECT 0.05*avg(netpaid) FROM ssales)
         ORDER BY c_last_name, c_first_name, s_store_name.
    Description: Joins store_sales, store_returns, store, item, customer, customer_address; groups
                 across 10 keys to form ssales; then computes per (last, first, store_name) sum of
                 netpaid for peach-colored items, filtered by threshold based on overall ssales avg.
    Params:
      market_id (int): store market id filter (s_market_id=8).
      color_val (str): item color filter ('peach').
      threshold_factor (float): threshold multiplier (0.05).
    """
    df_ss = tables["store_sales"]
    df_sr = tables["store_returns"]
    df_store = tables["store"]
    df_item = tables["item"]
    df_cust = tables["customer"]
    df_addr = tables["customer_address"]

    # Filter store
    store_f = df_store[df_store["s_market_id"] == market_id][
        ["s_store_sk", "s_zip", "s_store_name", "s_state"]
    ]

    # Join store_sales with store_returns on (ticket_number, item_sk)
    ss_cols = df_ss[
        ["ss_ticket_number", "ss_item_sk", "ss_customer_sk", "ss_store_sk", "ss_net_paid"]
    ]
    sr_cols = df_sr[["sr_ticket_number", "sr_item_sk"]]
    j = ss_cols.merge(
        sr_cols,
        left_on=["ss_ticket_number", "ss_item_sk"],
        right_on=["sr_ticket_number", "sr_item_sk"],
        how="inner",
    )

    # Join with item
    item_cols = df_item[
        ["i_item_sk", "i_color", "i_current_price", "i_manager_id", "i_units", "i_size"]
    ]
    j = j.merge(item_cols, left_on="ss_item_sk", right_on="i_item_sk", how="inner")

    # Join with customer
    cust_cols = df_cust[
        ["c_customer_sk", "c_current_addr_sk", "c_birth_country", "c_last_name", "c_first_name"]
    ]
    j = j.merge(cust_cols, left_on="ss_customer_sk", right_on="c_customer_sk", how="inner")

    # Join with store
    j = j.merge(store_f, left_on="ss_store_sk", right_on="s_store_sk", how="inner")

    # Join with customer_address on c_current_addr_sk = ca_address_sk and s_zip = ca_zip
    addr_cols = df_addr[["ca_address_sk", "ca_country", "ca_zip", "ca_state"]]
    j = j.merge(addr_cols, left_on="c_current_addr_sk", right_on="ca_address_sk", how="inner")

    # Filter s_zip = ca_zip and c_birth_country != upper(ca_country)
    j = j[j["s_zip"] == j["ca_zip"]]
    j = j[j["c_birth_country"] != j["ca_country"].str.upper()]

    if len(j) == 0:
        return cudf.DataFrame(
            {
                "c_last_name": cudf.Series([], dtype="object"),
                "c_first_name": cudf.Series([], dtype="object"),
                "s_store_name": cudf.Series([], dtype="object"),
                "paid": cudf.Series([], dtype="float64"),
            }
        )

    # Build ssales CTE: group by 10 keys, sum(ss_net_paid)
    group_keys_full = [
        "c_last_name",
        "c_first_name",
        "s_store_name",
        "ca_state",
        "s_state",
        "i_color",
        "i_current_price",
        "i_manager_id",
        "i_units",
        "i_size",
    ]
    ssales = (
        j.groupby(group_keys_full, dropna=False)["ss_net_paid"]
        .sum()
        .reset_index()
        .rename(columns={"ss_net_paid": "netpaid"})
    )

    # Build final group id over (c_last_name, c_first_name, s_store_name)
    final_keys = ["c_last_name", "c_first_name", "s_store_name"]
    final_groups_df = (
        ssales[final_keys].drop_duplicates().sort_values(final_keys).reset_index(drop=True)
    )
    final_groups_df["__final_gid"] = cudf.Series(
        cp.arange(len(final_groups_df), dtype="int64")
    )
    ssales = ssales.merge(final_groups_df, on=final_keys, how="left")

    # Tensors for core
    netpaid_t = torch.as_tensor(ssales["netpaid"].astype("float64").to_cupy(), dtype=torch.float64)
    # group_ids_full: each row of ssales is its own bucket -> identity mapping
    n_full = len(ssales)
    group_ids_full_t = torch.arange(n_full, dtype=torch.int64, device=netpaid_t.device)

    color_is_peach_t = torch.as_tensor(
        (ssales["i_color"] == color_val).astype("bool").to_cupy()
    )
    final_gid_t = torch.as_tensor(ssales["__final_gid"].astype("int64").to_cupy(), dtype=torch.int64)
    n_final = len(final_groups_df)

    final_idx_t, paid_t = _query_core(
        netpaid_t,
        group_ids_full_t,
        color_is_peach_t,
        final_gid_t,
        n_full,
        n_final,
        threshold_factor,
    )

    # Build result DataFrame using final_groups_df rows at final_idx_t
    final_idx_cp = cp.asarray(final_idx_t)
    out = final_groups_df.iloc[final_idx_cp].reset_index(drop=True)
    out = out.drop(columns=["__final_gid"])
    out["paid"] = cudf.Series(cp.asarray(paid_t))

    out = out.sort_values(final_keys).reset_index(drop=True)
    return out[["c_last_name", "c_first_name", "s_store_name", "paid"]]
