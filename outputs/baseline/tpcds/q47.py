import torch
import cudf
import pandas as pd
from typing import Tuple


def _query_core(
    grp_id: torch.Tensor,            # int64 group key per row (i_category,i_brand,s_store_name,s_company_name)
    year_grp_id: torch.Tensor,       # int64 group key with year too
    d_year: torch.Tensor,            # int32
    d_moy: torch.Tensor,             # int32
    sum_sales: torch.Tensor,         # float64 (already aggregated rows)
    target_year: int,
    threshold: float,
    top_n: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Compute avg_monthly_sales over (i_category,i_brand,s_store_name,s_company_name,d_year)
    # Using scatter-mean by year_grp_id
    # First, sort by year_grp_id to compute mean per group
    n = sum_sales.shape[0]

    # avg per year_grp
    unique_yg, inv_yg = torch.unique(year_grp_id, return_inverse=True)
    sums = torch.zeros(unique_yg.shape[0], dtype=torch.float64, device=sum_sales.device)
    cnts = torch.zeros(unique_yg.shape[0], dtype=torch.float64, device=sum_sales.device)
    sums.scatter_add_(0, inv_yg, sum_sales)
    cnts.scatter_add_(0, inv_yg, torch.ones_like(sum_sales))
    avg_monthly_sales = (sums / cnts)[inv_yg]

    # Compute rank() over (grp_id) order by d_year, d_moy
    # Sort rows by (grp_id, d_year, d_moy)
    # Build composite sort key: grp_id is int64; combine with year*100+moy for secondary
    sec = d_year.to(torch.int64) * 100 + d_moy.to(torch.int64)
    # Stable sort: first by sec, then by grp_id (so primary takes precedence)
    idx1 = torch.argsort(sec, stable=True)
    grp_sorted_once = grp_id[idx1]
    idx2 = torch.argsort(grp_sorted_once, stable=True)
    order = idx1[idx2]

    # Now in 'order', rows are sorted by grp_id, then d_year, then d_moy
    grp_ord = grp_id[order]
    # rank within each grp = position within group (1-based)
    # find group boundaries
    is_new = torch.ones_like(grp_ord, dtype=torch.bool)
    is_new[1:] = grp_ord[1:] != grp_ord[:-1]
    # group_start_pos: cumulative max of position where is_new
    pos = torch.arange(grp_ord.shape[0], device=grp_ord.device, dtype=torch.int64)
    group_start = torch.where(is_new, pos, torch.zeros_like(pos))
    # cummax
    group_start = torch.cummax(group_start, dim=0).values
    rn_sorted = pos - group_start + 1  # 1-based rank

    # scatter back rn to original order
    rn = torch.empty_like(rn_sorted)
    rn[order] = rn_sorted

    # Now do self-join: for each row v1, find v1_lag with same grp_id and rn = v1.rn - 1, v1_lead with rn = v1.rn + 1
    # Build dict via sort by (grp_id, rn) -> we have order already which is sorted by grp_id, year, moy => rn matches position
    # In 'order' array, within group, position 0 has rn=1, etc. So we can index lag/lead easily on sorted array.
    # For each row i, lag is order[i-1] if same group (rn-1), lead is order[i+1] if same group (rn+1)
    sum_sorted = sum_sales[order]
    grp_sorted = grp_ord
    # lag
    has_lag = torch.zeros_like(grp_sorted, dtype=torch.bool)
    has_lag[1:] = grp_sorted[1:] == grp_sorted[:-1]
    psum_sorted = torch.zeros_like(sum_sorted)
    psum_sorted[1:] = sum_sorted[:-1]
    # lead
    has_lead = torch.zeros_like(grp_sorted, dtype=torch.bool)
    has_lead[:-1] = grp_sorted[:-1] == grp_sorted[1:]
    nsum_sorted = torch.zeros_like(sum_sorted)
    nsum_sorted[:-1] = sum_sorted[1:]

    # Map back
    psum = torch.empty_like(sum_sales)
    nsum = torch.empty_like(sum_sales)
    has_lag_full = torch.empty_like(has_lag)
    has_lead_full = torch.empty_like(has_lead)
    psum[order] = psum_sorted
    nsum[order] = nsum_sorted
    has_lag_full[order] = has_lag
    has_lead_full[order] = has_lead

    # Now apply final filter:
    # d_year = target_year, avg_monthly_sales > 0, abs(sum-avg)/avg > threshold, has_lag and has_lead
    cond = (d_year == target_year) & (avg_monthly_sales > 0.0) & has_lag_full & has_lead_full
    # case expression
    diff = sum_sales.to(torch.float64) - avg_monthly_sales
    ratio = torch.abs(diff) / torch.where(avg_monthly_sales > 0.0, avg_monthly_sales, torch.ones_like(avg_monthly_sales))
    cond = cond & (ratio > threshold)

    sel = torch.nonzero(cond, as_tuple=True)[0]

    sort_key = diff[sel]
    # take smallest by sort_key
    k = min(top_n, sel.shape[0])
    sub_order = torch.argsort(sort_key, stable=True)[:k]
    final_idx = sel[sub_order]

    return (
        final_idx,
        d_year[final_idx],
        d_moy[final_idx],
        avg_monthly_sales[final_idx],
        sum_sales[final_idx],
        diff[final_idx],
    ), psum[final_idx], nsum[final_idx]


def run_query(
    tables: dict[str, cudf.DataFrame],
    target_year: int = 1999,
    threshold: float = 0.1,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q47 variant — compares monthly sales to average monthly sales per store/brand/category,
         filtering deviations > 10%, with previous and next month sums via window self-join.
    Description: Build CTE v1 (sum_sales, avg_monthly_sales over year, rn ordered by year,moy),
                 self-join to get psum (rn-1) and nsum (rn+1), filter d_year=target_year and
                 |sum-avg|/avg > threshold, ORDER BY (sum-avg), keys; LIMIT top_n.
    Params:
        target_year (int): year filter literal (1999).
        threshold (float): deviation threshold (0.1).
        top_n (int): LIMIT (100).
    """
    df_item = tables["item"]
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]

    # Filter date_dim
    dd = df_date_dim[
        ((df_date_dim["d_year"] == target_year))
        | ((df_date_dim["d_year"] == target_year - 1) & (df_date_dim["d_moy"] == 12))
        | ((df_date_dim["d_year"] == target_year + 1) & (df_date_dim["d_moy"] == 1))
    ][["d_date_sk", "d_year", "d_moy"]]

    # Joins
    j = df_store_sales[["ss_item_sk", "ss_sold_date_sk", "ss_store_sk", "ss_sales_price"]].merge(
        dd, left_on="ss_sold_date_sk", right_on="d_date_sk"
    )
    j = j.merge(
        df_store[["s_store_sk", "s_store_name", "s_company_name"]],
        left_on="ss_store_sk", right_on="s_store_sk",
    )
    j = j.merge(
        df_item[["i_item_sk", "i_category", "i_brand"]],
        left_on="ss_item_sk", right_on="i_item_sk",
    )

    # Group by (i_category,i_brand,s_store_name,s_company_name,d_year,d_moy) sum(ss_sales_price)
    g = (
        j.groupby(
            ["i_category", "i_brand", "s_store_name", "s_company_name", "d_year", "d_moy"],
            as_index=False,
        )["ss_sales_price"].sum()
        .rename(columns={"ss_sales_price": "sum_sales"})
    )

    # Build group ids using factorize via cudf
    # Use string concat to encode the 4-key group (cat,brand,store,company)
    sep = cudf.Series(["|"] * len(g))
    key4 = (
        g["i_category"].astype("str") + sep
        + g["i_brand"].astype("str") + sep
        + g["s_store_name"].astype("str") + sep
        + g["s_company_name"].astype("str")
    )
    key5 = key4 + sep + g["d_year"].astype("str")

    # Convert keys to integer codes via categorical
    grp_codes = key4.astype("category").cat.codes.astype("int64")
    yg_codes = key5.astype("category").cat.codes.astype("int64")

    grp_id_t = torch.as_tensor(grp_codes.to_cupy())
    yg_id_t = torch.as_tensor(yg_codes.to_cupy())
    d_year_t = torch.as_tensor(g["d_year"].astype("int32").to_cupy())
    d_moy_t = torch.as_tensor(g["d_moy"].astype("int32").to_cupy())
    sum_sales_t = torch.as_tensor(g["sum_sales"].astype("float64").to_cupy())

    (idx_pack, psum_t, nsum_t) = _query_core(
        grp_id_t, yg_id_t, d_year_t, d_moy_t, sum_sales_t,
        int(target_year), float(threshold), int(top_n),
    )
    final_idx, dy_t, dm_t, avg_t, ss_t, diff_t = idx_pack

    # Materialize result with key columns from g via host-side gather
    final_idx_cpu = final_idx.cpu().numpy()
    g_sel = g.iloc[final_idx_cpu].reset_index(drop=True)

    result = cudf.DataFrame({
        "i_category": g_sel["i_category"],
        "i_brand": g_sel["i_brand"],
        "s_store_name": g_sel["s_store_name"],
        "s_company_name": g_sel["s_company_name"],
        "d_year": g_sel["d_year"],
        "d_moy": g_sel["d_moy"],
        "avg_monthly_sales": cudf.Series(avg_t),
        "sum_sales": cudf.Series(ss_t),
        "psum": cudf.Series(psum_t),
        "nsum": cudf.Series(nsum_t),
    })
    return result
