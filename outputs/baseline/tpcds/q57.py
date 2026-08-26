```python
import torch
import cudf
from typing import Tuple


def _query_core(
    i_category_id: torch.Tensor,
    i_brand_id: torch.Tensor,
    cc_name_id: torch.Tensor,
    d_year: torch.Tensor,
    d_moy: torch.Tensor,
    sum_sales: torch.Tensor,
    target_year: int,
    threshold: float,
    top_n: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = sum_sales.shape[0]
    device = sum_sales.device
    if n == 0:
        ei = torch.empty(0, dtype=torch.int64, device=device)
        ef = torch.empty(0, dtype=torch.float64, device=device)
        return (ei, ei, ei, ei, ei, ef, ef, ef, ef)

    order = torch.arange(n, device=device)
    for key in [d_year, cc_name_id, i_brand_id, i_category_id]:
        s = torch.argsort(key[order], stable=True)
        order = order[s]
    cat_s = i_category_id[order]
    brand_s = i_brand_id[order]
    cc_s = cc_name_id[order]
    year_s = d_year[order]
    sum_s = sum_sales[order]

    grp_change = torch.zeros(n, dtype=torch.bool, device=device)
    grp_change[0] = True
    if n > 1:
        grp_change[1:] = (
            (cat_s[1:] != cat_s[:-1])
            | (brand_s[1:] != brand_s[:-1])
            | (cc_s[1:] != cc_s[:-1])
            | (year_s[1:] != year_s[:-1])
        )
    grp_id_sorted = torch.cumsum(grp_change.to(torch.int64), dim=0) - 1
    num_groups = int(grp_id_sorted[-1].item()) + 1

    grp_sum = torch.zeros(num_groups, dtype=torch.float64, device=device)
    grp_cnt = torch.zeros(num_groups, dtype=torch.float64, device=device)
    grp_sum.scatter_add_(0, grp_id_sorted, sum_s.to(torch.float64))
    grp_cnt.scatter_add_(0, grp_id_sorted, torch.ones(n, dtype=torch.float64, device=device))
    grp_avg = grp_sum / grp_cnt
    avg_sorted = grp_avg[grp_id_sorted]
    avg_monthly_sales = torch.empty_like(avg_sorted)
    avg_monthly_sales[order] = avg_sorted

    order2 = torch.arange(n, device=device)
    for key in [d_moy, d_year, cc_name_id, i_brand_id, i_category_id]:
        s = torch.argsort(key[order2], stable=True)
        order2 = order2[s]
    cat2 = i_category_id[order2]
    brand2 = i_brand_id[order2]
    cc2 = cc_name_id[order2]
    grp_change2 = torch.zeros(n, dtype=torch.bool, device=device)
    grp_change2[0] = True
    if n > 1:
        grp_change2[1:] = (
            (cat2[1:] != cat2[:-1])
            | (brand2[1:] != brand2[:-1])
            | (cc2[1:] != cc2[:-1])
        )
    grp_id2 = torch.cumsum(grp_change2.to(torch.int64), dim=0) - 1
    num_groups2 = int(grp_id2[-1].item()) + 1
    pos = torch.arange(n, device=device, dtype=torch.int64)
    first_pos = torch.zeros(num_groups2, dtype=torch.int64, device=device)
    first_pos[grp_id2[grp_change2]] = pos[grp_change2]
    rank_sorted = pos - first_pos[grp_id2] + 1
    rn = torch.empty_like(rank_sorted)
    rn[order2] = rank_sorted

    cat_max = int(i_category_id.max().item()) + 1
    brand_max = int(i_brand_id.max().item()) + 1
    cc_max = int(cc_name_id.max().item()) + 1
    rn_max = int(rn.max().item()) + 2

    def encode(cat: torch.Tensor, brand: torch.Tensor, cc: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return (((cat.to(torch.int64) * brand_max + brand.to(torch.int64)) * cc_max
                 + cc.to(torch.int64)) * rn_max + r.to(torch.int64))

    key_self = encode(i_category_id, i_brand_id, cc_name_id, rn)
    key_lag = encode(i_category_id, i_brand_id, cc_name_id, rn - 1)
    key_lead = encode(i_category_id, i_brand_id, cc_name_id, rn + 1)
    sorted_keys, sort_idx = torch.sort(key_self)
    nlen = sorted_keys.shape[0]

    def lookup(query: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p = torch.searchsorted(sorted_keys, query)
        p_clamped = torch.clamp(p, max=nlen - 1)
        found = (p < nlen) & (sorted_keys[p_clamped] == query)
        idx_out = torch.where(found, sort_idx[p_clamped], torch.zeros_like(query))
        return idx_out, found

    lag_idx, lag_found = lookup(key_lag)
    lead_idx, lead_found = lookup(key_lead)
    valid = lag_found & lead_found & (d_year == target_year) & (avg_monthly_sales > 0)
    sum_f = sum_sales.to(torch.float64)
    diff = sum_f - avg_monthly_sales
    ratio = torch.where(avg_monthly_sales > 0, torch.abs(diff) / avg_monthly_sales,
                        torch.zeros_like(avg_monthly_sales))
    valid = valid & (ratio > threshold)

    sel = torch.nonzero(valid, as_tuple=True)[0]
    cat_o = i_category_id[sel]
    brand_o = i_brand_id[sel]
    cc_o = cc_name_id[sel]
    year_o = d_year[sel]
    moy_o = d_moy[sel]
    avg_o = avg_monthly_sales[sel]
    sum_o = sum_f[sel]
    psum_o = sum_f[lag_idx[sel]]
    nsum_o = sum_f[lead_idx[sel]]
    diff_o = sum_o - avg_o

    order3 = torch.arange(sel.shape[0], device=device)
    for key in [nsum_o, psum_o, sum_o, avg_o, moy_o, year_o, cc_o, brand_o, cat_o, diff_o]:
        s = torch.argsort(key[order3], stable=True)
        order3 = order3[s]
    order3 = order3[:top_n]

    return (cat_o[order3], brand_o[order3], cc_o[order3],
            year_o[order3], moy_o[order3],
            avg_o[order3], sum_o[order3], psum_o[order3], nsum_o[order3])


def run_query(
    tables: dict[str, cudf.DataFrame],
    target_year: int = 1999,
    threshold: float = 0.1,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q57 - monthly catalog sales deviation with rank-based self-join.
    Description: Joins catalog_sales/date_dim/call_center/item; groups by
                 (i_category, i_brand, cc_name, d_year, d_moy) summing cs_sales_price;
                 computes window avg over (cat,brand,cc,year) and rank over
                 (cat,brand,cc) ORDER BY (year, moy); self-joins on rn+/-1 for psum/nsum;
                 filters and orders, limit top_n.
    Params:
        target_year (int): Reporting year (default 1999).
        threshold (float): Deviation cutoff (default 0.1).
        top_n (int): Row limit (default 100).
    """
    df_cs = tables["catalog_sales"]
    df_dd = tables["date_dim"]
    df_cc = tables["call_center"]
    df_it = tables["item"]

    yr_lo = target_year - 1
    yr_hi = target_year + 1
    dd = df_dd[
        (df_dd["d_year"] == target_year)
        | ((df_dd["d_year"] == yr_lo) & (df_dd["d_moy"] == 12))
        | ((df_dd["d_year"] == yr_hi) & (df_dd["d_moy"] == 1))
    ][["d_date_sk", "d_year", "d_moy"]]

    cs = df_cs[["cs_item_sk", "cs_sold_date_sk", "cs_call_center_sk", "cs_sales_price"]]
    cs = cs.dropna(subset=["cs_item_sk", "cs_sold_date_sk", "cs_call_center_sk"])

    j1 = cs.merge(dd, left_on="cs_sold_date_sk", right_on="d_date_sk")
    j2 = j1.merge(df_cc[["cc_call_center_sk", "cc_name"]],
                  left_on="cs_call_center_sk", right_on="cc_call_center_sk")
    j3 = j2.merge(df_it[["i_item_sk", "i_category", "i_brand"]],
                  left_on="cs_item_sk", right_on="i_item_sk")

    grouped = (j3.groupby(["i_category", "i_brand", "cc_name", "d_year", "d_moy"], dropna=False)
                  .agg({"cs_sales_price": "sum"})
                  .reset_index()
                  .rename(columns={"cs_sales_price": "sum_sales"}))

    cat_codes_s, cat_uniques = grouped["i_category"].factorize()
    brand_codes_s, brand_uniques = grouped["i_brand"].factorize()
    cc_codes_s, cc_uniques = grouped["cc_name"].factorize()

    cat_codes = cudf.Series(cat_codes_s).astype("int64")
    brand_codes = cudf.Series(brand_codes_s).astype("int64")
    cc_codes = cudf.Series(cc_codes_s).astype("int64")

    cat_t = torch.as_tensor(cat_codes.to_cupy())
    brand_t = torch.as_tensor(brand_codes.to_cupy())
    cc_t = torch.as_tensor(cc_codes.to_cupy())
    year_t = torch.as_tensor(grouped["d_year"].astype("int64").to_cupy())
    moy_t = torch.as_tensor(grouped["d_moy"].astype("int64").to_cupy())
    sum_t = torch.as_tensor(grouped["sum_sales"].astype("float64").to_cupy(), dtype=torch.float64)

    (cat_o, brand_o, cc_o, year_o, moy_o,
     avg_o, sum_o, psum_o, nsum_o) = _query_core(
        cat_t, brand_t, cc_t, year_t, moy_t, sum_t,
        int(target_year), float(threshold), int(top_n),
    )

    cat_uniques_ser = cudf.Series(cat_uniques).reset_index(drop=True)
    brand_uniques_ser = cudf.Series(brand_uniques).reset_index(drop=True)
    cc_u
