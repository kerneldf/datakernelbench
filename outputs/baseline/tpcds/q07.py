import torch
import cudf

def _query_core(
    item_id_codes: torch.Tensor,
    ss_quantity: torch.Tensor,
    q_valid: torch.Tensor,
    ss_list_price: torch.Tensor,
    lp_valid: torch.Tensor,
    ss_coupon_amt: torch.Tensor,
    ca_valid: torch.Tensor,
    ss_sales_price: torch.Tensor,
    sp_valid: torch.Tensor,
    n_groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = ss_quantity.device
    idx = item_id_codes.to(torch.int64)

    def agg(values: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = torch.zeros(n_groups, dtype=torch.float64, device=device)
        c = torch.zeros(n_groups, dtype=torch.float64, device=device)
        vf = valid.to(torch.float64)
        s.scatter_add_(0, idx, values.to(torch.float64) * vf)
        c.scatter_add_(0, idx, vf)
        return s, c

    sum_q, cnt_q = agg(ss_quantity, q_valid)
    sum_lp, cnt_lp = agg(ss_list_price, lp_valid)
    sum_ca, cnt_ca = agg(ss_coupon_amt, ca_valid)
    sum_sp, cnt_sp = agg(ss_sales_price, sp_valid)

    cnt_any = torch.zeros(n_groups, dtype=torch.float64, device=device)
    cnt_any.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
    nonempty = cnt_any > 0
    group_ids = torch.nonzero(nonempty, as_tuple=False).squeeze(1)

    def safe_div(s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        out = torch.full_like(s, float("nan"))
        m = c > 0
        out[m] = s[m] / c[m]
        return out[group_ids]

    return (
        group_ids,
        safe_div(sum_q, cnt_q),
        safe_div(sum_lp, cnt_lp),
        safe_div(sum_ca, cnt_ca),
        safe_div(sum_sp, cnt_sp),
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    gender_val: str = "M",
    marital_val: str = "S",
    education_val: str = "College",
    channel_email_val: str = "N",
    channel_event_val: str = "N",
    year_val: int = 2000,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, avg(ss_quantity) agg1, avg(ss_list_price) agg2,
                avg(ss_coupon_amt) agg3, avg(ss_sales_price) agg4
         FROM store_sales, customer_demographics, date_dim, item, promotion
         WHERE ss_sold_date_sk=d_date_sk AND ss_item_sk=i_item_sk
           AND ss_cdemo_sk=cd_demo_sk AND ss_promo_sk=p_promo_sk
           AND cd_gender='M' AND cd_marital_status='S' AND cd_education_status='College'
           AND (p_channel_email='N' OR p_channel_event='N') AND d_year=2000
         GROUP BY i_item_id ORDER BY i_item_id LIMIT 100;
    Description: Per-item AVG with proper NULL handling on filters, joins, and aggregates.
    Params: filter literals and limit.
    """
    df_ss = tables["store_sales"]
    df_cd = tables["customer_demographics"]
    df_dd = tables["date_dim"]
    df_it = tables["item"]
    df_pr = tables["promotion"]

    # customer_demographics filter
    cd_mask = (
        (df_cd["cd_gender"].fillna("") == gender_val)
        & (df_cd["cd_marital_status"].fillna("") == marital_val)
        & (df_cd["cd_education_status"].fillna("") == education_val)
    )
    cd_f = df_cd[cd_mask][["cd_demo_sk"]]
    cd_f = cd_f[~cd_f["cd_demo_sk"].isna()].reset_index(drop=True)

    # date_dim filter
    dd_mask = df_dd["d_year"].fillna(-1) == year_val
    dd_f = df_dd[dd_mask][["d_date_sk"]]
    dd_f = dd_f[~dd_f["d_date_sk"].isna()].reset_index(drop=True)

    # promotion filter
    email_eq = (df_pr["p_channel_email"].fillna("") == channel_email_val)
    event_eq = (df_pr["p_channel_event"].fillna("") == channel_event_val)
    pr_mask = email_eq | event_eq
    pr_f = df_pr[pr_mask][["p_promo_sk"]]
    pr_f = pr_f[~pr_f["p_promo_sk"].isna()].reset_index(drop=True)

    # item
    it_f = df_it[["i_item_sk", "i_item_id"]]
    it_f = it_f[~it_f["i_item_sk"].isna()].reset_index(drop=True)

    # Filter store_sales: drop rows with any NULL join key
    ss = df_ss[
        [
            "ss_sold_date_sk",
            "ss_item_sk",
            "ss_cdemo_sk",
            "ss_promo_sk",
            "ss_quantity",
            "ss_list_price",
            "ss_coupon_amt",
            "ss_sales_price",
        ]
    ]
    ss_keymask = (
        (~ss["ss_sold_date_sk"].isna())
        & (~ss["ss_item_sk"].isna())
        & (~ss["ss_cdemo_sk"].isna())
        & (~ss["ss_promo_sk"].isna())
    )
    ss = ss[ss_keymask].reset_index(drop=True)

    j = ss.merge(dd_f, left_on="ss_sold_date_sk", right_on="d_date_sk", how="inner")
    j = j.merge(cd_f, left_on="ss_cdemo_sk", right_on="cd_demo_sk", how="inner")
    j = j.merge(pr_f, left_on="ss_promo_sk", right_on="p_promo_sk", how="inner")
    j = j.merge(it_f, left_on="ss_item_sk", right_on="i_item_sk", how="inner")

    j = j[~j["i_item_id"].isna()].reset_index(drop=True)

    # Per-column validity masks
    q_valid = (~j["ss_quantity"].isna()).astype("int8")
    lp_valid = (~j["ss_list_price"].isna()).astype("int8")
    ca_valid = (~j["ss_coupon_amt"].isna()).astype("int8")
    sp_valid = (~j["ss_sales_price"].isna()).astype("int8")

    q_vals = j["ss_quantity"].fillna(0).astype("float64")
    lp_vals = j["ss_list_price"].fillna(0).astype("float64")
    ca_vals = j["ss_coupon_amt"].fillna(0).astype("float64")
    sp_vals = j["ss_sales_price"].fillna(0).astype("float64")

    # Build sorted unique item id list and code mapping
    unique_ids = j["i_item_id"].drop_duplicates().sort_values().reset_index(drop=True)
    n_groups = int(len(unique_ids))

    code_map = cudf.DataFrame(
        {
            "i_item_id": unique_ids,
            "_code": cudf.Series(range(n_groups), dtype="int32"),
        }
    )

    j_rowid = j[["i_item_id"]].reset_index(drop=True)
    j_rowid["_rowid"] = cudf.Series(range(len(j_rowid)), dtype="int64")
    j_coded = j_rowid.merge(code_map, on="i_item_id", how="left")
    j_coded = j_coded.sort_values("_rowid").reset_index(drop=True)
    codes = j_coded["_code"].astype("int32")

    item_id_codes_t = torch.as_tensor(codes.to_cupy(), dtype=torch.int32)
    q_t = torch.as_tensor(q_vals.to_cupy(), dtype=torch.float64)
    lp_t = torch.as_tensor(lp_vals.to_cupy(), dtype=torch.float64)
    ca_t = torch.as_tensor(ca_vals.to_cupy(), dtype=torch.float64)
    sp_t = torch.as_tensor(sp_vals.to_cupy(), dtype=torch.float64)
    qv_t = torch.as_tensor(q_valid.to_cupy(), dtype=torch.int8)
    lpv_t = torch.as_tensor(lp_valid.to_cupy(), dtype=torch.int8)
    cav_t = torch.as_tensor(ca_valid.to_cupy(), dtype=torch.int8)
    spv_t = torch.as_tensor(sp_valid.to_cupy(), dtype=torch.int8)

    gid_t, a1_t, a2_t, a3_t, a4_t = _query_core(
        item_id_codes_t, q_t, qv_t, lp_t, lpv_t, ca_t, cav_t, sp_t, spv_t, n_groups
    )

    gid_series = cudf.Series(gid_t).astype("int32")
    result = cudf.DataFrame(
        {
            "_code": gid_series,
            "agg1": cudf.Series(a1_t),
            "agg2": cudf.Series(a2_t),
            "agg3": cudf.Series(a3_t),
            "agg4": cudf.Series(a4_t),
        }
    )
    code_lookup = cudf.DataFrame(
        {
            "_code": cudf.Series(range(n_groups), dtype="int32"),
            "i_item_id": unique_ids,
        }
    )
    result = result.merge(code_lookup, on="_code", how="left")
    result = result[["i_item_id", "agg1", "agg2", "agg3", "agg4"]]
    result = result.sort_values("i_item_id").head(top_n).reset_index(drop=True)
    return result
