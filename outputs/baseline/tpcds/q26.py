import torch
import cudf
import typing


def _query_core(
    agg1: torch.Tensor,
    agg2: torch.Tensor,
    agg3: torch.Tensor,
    agg4: torch.Tensor,
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = agg1.shape[0]
    k = min(top_n, n)
    idx = torch.arange(k, dtype=torch.int64, device=agg1.device)
    return idx, agg1[:k], agg2[:k], agg3[:k], agg4[:k]


def run_query(
    tables: dict[str, cudf.DataFrame],
    cd_gender_val: str = "M",
    cd_marital_status_val: str = "S",
    cd_education_status_val: str = "College",
    p_channel_email_val: str = "N",
    p_channel_event_val: str = "N",
    d_year_val: int = 2000,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT i_item_id, avg(cs_quantity) agg1, avg(cs_list_price) agg2,
         avg(cs_coupon_amt) agg3, avg(cs_sales_price) agg4
         FROM catalog_sales, customer_demographics, date_dim, item, promotion
         WHERE cs_sold_date_sk = d_date_sk AND cs_item_sk = i_item_sk
           AND cs_bill_cdemo_sk = cd_demo_sk AND cs_promo_sk = p_promo_sk
           AND cd_gender = 'M' AND cd_marital_status = 'S'
           AND cd_education_status = 'College'
           AND (p_channel_email = 'N' OR p_channel_event = 'N')
           AND d_year = 2000
         GROUP BY i_item_id ORDER BY i_item_id LIMIT 100;
    Description: Per-item average sales metrics for catalog_sales restricted by demographics,
    year, and promotion channel filters.
    """
    df_cs = tables["catalog_sales"]
    df_cd = tables["customer_demographics"]
    df_dd = tables["date_dim"]
    df_item = tables["item"]
    df_promo = tables["promotion"]

    # Filter customer_demographics
    cd_f = df_cd[
        (df_cd["cd_gender"] == cd_gender_val)
        & (df_cd["cd_marital_status"] == cd_marital_status_val)
        & (df_cd["cd_education_status"] == cd_education_status_val)
    ][["cd_demo_sk"]]

    # Filter date_dim
    dd_f = df_dd[df_dd["d_year"] == d_year_val][["d_date_sk"]]

    # Filter promotion: (p_channel_email = 'N' OR p_channel_event = 'N')
    # Use fillna to ensure NULLs don't cause issues — SQL: NULL='N' is unknown,
    # so neither side becomes TRUE for NULL; fillna with non-'N' sentinel preserves that.
    pe = df_promo["p_channel_email"].fillna("__NULL__")
    pv = df_promo["p_channel_event"].fillna("__NULL__")
    promo_mask = (pe == p_channel_email_val) | (pv == p_channel_event_val)
    promo_f = df_promo[promo_mask][["p_promo_sk"]]

    cs_cols = df_cs[
        [
            "cs_sold_date_sk",
            "cs_item_sk",
            "cs_bill_cdemo_sk",
            "cs_promo_sk",
            "cs_quantity",
            "cs_list_price",
            "cs_coupon_amt",
            "cs_sales_price",
        ]
    ]

    # Inner joins (NULL keys naturally don't match)
    j = cs_cols.merge(dd_f, left_on="cs_sold_date_sk", right_on="d_date_sk")
    j = j.merge(cd_f, left_on="cs_bill_cdemo_sk", right_on="cd_demo_sk")
    j = j.merge(promo_f, left_on="cs_promo_sk", right_on="p_promo_sk")
    j = j.merge(df_item[["i_item_sk", "i_item_id"]], left_on="cs_item_sk", right_on="i_item_sk")

    # Drop rows where i_item_id is NULL (cannot be a group key)
    j = j.dropna(subset=["i_item_id"])

    if len(j) == 0:
        return cudf.DataFrame({
            "i_item_id": cudf.Series([], dtype="object"),
            "agg1": cudf.Series([], dtype="float64"),
            "agg2": cudf.Series([], dtype="float64"),
            "agg3": cudf.Series([], dtype="float64"),
            "agg4": cudf.Series([], dtype="float64"),
        })

    # Use cuDF groupby for SQL-equivalent AVG semantics (NULL-aware per column).
    # Cast measures to float64 to ensure float averages.
    grouped_input = cudf.DataFrame({
        "i_item_id": j["i_item_id"],
        "cs_quantity": j["cs_quantity"].astype("float64"),
        "cs_list_price": j["cs_list_price"].astype("float64"),
        "cs_coupon_amt": j["cs_coupon_amt"].astype("float64"),
        "cs_sales_price": j["cs_sales_price"].astype("float64"),
    })

    agg_df = grouped_input.groupby("i_item_id", as_index=False, sort=True).mean()
    agg_df = agg_df.sort_values("i_item_id").reset_index(drop=True)

    # Pass aggregated arrays through torch core (identity + limit)
    a1_t = torch.as_tensor(agg_df["cs_quantity"].to_cupy(), dtype=torch.float64)
    a2_t = torch.as_tensor(agg_df["cs_list_price"].to_cupy(), dtype=torch.float64)
    a3_t = torch.as_tensor(agg_df["cs_coupon_amt"].to_cupy(), dtype=torch.float64)
    a4_t = torch.as_tensor(agg_df["cs_sales_price"].to_cupy(), dtype=torch.float64)

    idx, a1, a2, a3, a4 = _query_core(a1_t, a2_t, a3_t, a4_t, top_n)

    k = int(idx.numel())
    item_ids = agg_df["i_item_id"].iloc[:k].reset_index(drop=True)

    return cudf.DataFrame({
        "i_item_id": item_ids,
        "agg1": cudf.Series(a1),
        "agg2": cudf.Series(a2),
        "agg3": cudf.Series(a3),
        "agg4": cudf.Series(a4),
    })
