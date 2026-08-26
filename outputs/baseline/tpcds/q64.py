import torch
import cudf
from typing import Tuple


def _query_core(cs1_cnt: torch.Tensor, cs2_cnt: torch.Tensor) -> torch.Tensor:
    return cs2_cnt <= cs1_cnt


def run_query(
    tables: dict[str, cudf.DataFrame],
    year1: int = 1999,
    year2: int = 2000,
    price_lo_b: float = 65.0,
    price_hi_a: float = 74.0,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q64 - cross_sales self-join on two syears.
    Description: Builds cs_ui CTE, multi-way join+groupby (cross_sales),
                 self-joins cs1 (syear=year1) vs cs2 (syear=year2) where cnt2<=cnt1.
    Params: year1, year2 (int); price_lo_b, price_hi_a (float).
    """
    # ---------- cs_ui CTE ----------
    df_cs = tables["catalog_sales"][["cs_item_sk", "cs_order_number", "cs_ext_list_price"]]
    df_cr = tables["catalog_returns"][[
        "cr_item_sk", "cr_order_number", "cr_refunded_cash", "cr_reversed_charge", "cr_store_credit"
    ]]
    csr = df_cs.merge(df_cr, left_on=["cs_item_sk", "cs_order_number"],
                      right_on=["cr_item_sk", "cr_order_number"])
    csr["refund"] = csr["cr_refunded_cash"] + csr["cr_reversed_charge"] + csr["cr_store_credit"]
    csr_g = csr.groupby("cs_item_sk", as_index=False).agg(
        sale=("cs_ext_list_price", "sum"), refund=("refund", "sum")
    )
    cs_ui = csr_g[csr_g["sale"] > 2.0 * csr_g["refund"]][["cs_item_sk"]]

    # ---------- item filter ----------
    df_item = tables["item"]
    colors = ["purple", "burlywood", "indian", "spring", "floral", "medium"]
    item_f = df_item[
        (df_item["i_color"].isin(colors))
        & (df_item["i_current_price"] >= price_lo_b)
        & (df_item["i_current_price"] <= price_hi_a)
    ][["i_item_sk", "i_product_name"]]

    # ---------- ss + sr ----------
    df_ss = tables["store_sales"][[
        "ss_store_sk", "ss_sold_date_sk", "ss_customer_sk", "ss_cdemo_sk",
        "ss_hdemo_sk", "ss_addr_sk", "ss_item_sk", "ss_ticket_number",
        "ss_promo_sk", "ss_wholesale_cost", "ss_list_price", "ss_coupon_amt",
    ]]
    df_sr = tables["store_returns"][["sr_item_sk", "sr_ticket_number"]]
    j = df_ss.merge(df_sr, left_on=["ss_item_sk", "ss_ticket_number"],
                    right_on=["sr_item_sk", "sr_ticket_number"])

    j = j.merge(cs_ui, left_on="ss_item_sk", right_on="cs_item_sk").drop(columns=["cs_item_sk"])
    j = j.merge(item_f, left_on="ss_item_sk", right_on="i_item_sk")

    df_dd = tables["date_dim"][["d_date_sk", "d_year"]]
    df_d1 = df_dd[(df_dd["d_year"] == year1) | (df_dd["d_year"] == year2)]
    j = j.merge(df_d1, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j = j.rename(columns={"d_year": "d1_year"}).drop(columns=["d_date_sk"])

    df_store = tables["store"][["s_store_sk", "s_store_name", "s_zip"]]
    j = j.merge(df_store, left_on="ss_store_sk", right_on="s_store_sk")

    df_c = tables["customer"][[
        "c_customer_sk", "c_current_cdemo_sk", "c_current_hdemo_sk",
        "c_current_addr_sk", "c_first_sales_date_sk", "c_first_shipto_date_sk",
    ]]
    j = j.merge(df_c, left_on="ss_customer_sk", right_on="c_customer_sk")

    df_cd = tables["customer_demographics"][["cd_demo_sk", "cd_marital_status"]]
    j = j.merge(df_cd, left_on="ss_cdemo_sk", right_on="cd_demo_sk")
    j = j.rename(columns={"cd_marital_status": "cd1_ms"}).drop(columns=["cd_demo_sk"])
    j = j.merge(df_cd, left_on="c_current_cdemo_sk", right_on="cd_demo_sk")
    j = j.rename(columns={"cd_marital_status": "cd2_ms"}).drop(columns=["cd_demo_sk"])
    j = j[j["cd1_ms"] != j["cd2_ms"]]

    df_hd = tables["household_demographics"][["hd_demo_sk", "hd_income_band_sk"]]
    j = j.merge(df_hd, left_on="ss_hdemo_sk", right_on="hd_demo_sk")
    j = j.rename(columns={"hd_income_band_sk": "hd1_ib"}).drop(columns=["hd_demo_sk"])
    j = j.merge(df_hd, left_on="c_current_hdemo_sk", right_on="hd_demo_sk")
    j = j.rename(columns={"hd_income_band_sk": "hd2_ib"}).drop(columns=["hd_demo_sk"])

    df_ad = tables["customer_address"][[
        "ca_address_sk", "ca_street_number", "ca_street_name", "ca_city", "ca_zip"
    ]]
    j = j.merge(df_ad, left_on="ss_addr_sk", right_on="ca_address_sk")
    j = j.rename(columns={
        "ca_street_number": "b_street_number", "ca_street_name": "b_street_name",
        "ca_city": "b_city", "ca_zip": "b_zip",
    }).drop(columns=["ca_address_sk"])
    j = j.merge(df_ad, left_on="c_current_addr_sk", right_on="ca_address_sk")
    j = j.rename(columns={
        "ca_street_number": "c_street_number", "ca_street_name": "c_street_name",
        "ca_city": "c_city", "ca_zip": "c_zip",
    }).drop(columns=["ca_address_sk"])

    df_ib = tables["income_band"][["ib_income_band_sk"]]
    j = j.merge(df_ib, left_on="hd1_ib", right_on="ib_income_band_sk").drop(columns=["ib_income_band_sk"])
    j = j.merge(df_ib, left_on="hd2_ib", right_on="ib_income_band_sk").drop(columns=["ib_income_band_sk"])

    df_p = tables["promotion"][["p_promo_sk"]]
    j = j.merge(df_p, left_on="ss_promo_sk", right_on="p_promo_sk")

    j = j.merge(df_dd, left_on="c_first_sales_date_sk", right_on="d_date_sk")
    j = j.rename(columns={"d_year": "d2_year"}).drop(columns=["d_date_sk"])
    j = j.merge(df_dd, left_on="c_first_shipto_date_sk", right_on="d_date_sk")
    j = j.rename(columns={"d_year": "d3_year"}).drop(columns=["d_date_sk"])

    group_cols = [
        "i_product_name", "i_item_sk", "s_store_name", "s_zip",
        "b_street_number", "b_street_name", "b_city", "b_zip",
        "c_street_number", "c_street_name", "c_city", "c_zip",
        "d1_year", "d2_year", "d3_year",
    ]
    # Use dropna=False so groups containing NULLs (which SQL GROUP BY keeps) are preserved.
    cs = j.groupby(group_cols, as_index=False, dropna=False).agg(
        cnt=("ss_item_sk", "count"),
        s1=("ss_wholesale_cost", "sum"),
        s2=("ss_list_price", "sum"),
        s3=("ss_coupon_amt", "sum"),
    )

    cs = cs.rename(columns={
        "i_product_name": "product_name", "i_item_sk": "item_sk",
        "s_store_name": "store_name", "s_zip": "store_zip", "d1_year": "syear",
    })

    cs1 = cs[cs["syear"] == year1][[
        "product_name", "item_sk", "store_name", "store_zip",
        "b_street_number", "b_street_name", "b_city", "b_zip",
        "c_street_number", "c_street_name", "c_city", "c_zip",
        "syear", "cnt", "s1", "s2", "s3",
    ]]
    cs2 = cs[cs["syear"] == year2][[
        "item_sk", "store_name", "store_zip", "syear", "cnt", "s1", "s2", "s3",
    ]].rename(columns={
        "syear": "syear_2", "cnt": "cnt_2",
        "s1": "s1_2", "s2": "s2_2", "s3": "s3_2",
    })

    # SQL equates store_name/store_zip including NULL=NULL semantics under join keys?
    # In SQL standard, NULL != NULL so those rows would not join. cuDF merge also
    # excludes NULL keys by default, which matches. We rely on default behavior.
    joined = cs1.merge(cs2, on=["item_sk", "store_name", "store_zip"])

    if len(joined) > 0:
        cnt1_t = torch.as_tensor(joined["cnt"].to_cupy(), dtype=torch.int64)
        cnt2_t = torch.as_tensor(joined["cnt_2"].to_cupy(), dtype=torch.int64)
        mask_t = _query_core(cnt1_t, cnt2_t)
        joined = joined[cudf.Series(mask_t)].reset_index(drop=True)

    out = cudf.DataFrame({
        "product_name": joined["product_name"],
        "store_name": joined["store_name"],
        "store_zip": joined["store_zip"],
        "b_street_number": joined["b_street_number"],
        "b_street_name": joined["b_street_name"],
        "b_city": joined["b_city"],
        "b_zip": joined["b_zip"],
        "c_street_number": joined["c_street_number"],
        "c_street_name": joined["c_street_name"],
        "c_city": joined["c_city"],
        "c_zip": joined["c_zip"],
        "cs1syear": joined["syear"],
        "cs1cnt": joined["cnt"],
        "s11": joined["s1"],
        "s21": joined["s2"],
        "s31": joined["s3"],
        "s12": joined["s1_2"],
        "s22": joined["s2_2"],
        "s32": joined["s3_2"],
        "syear": joined["syear_2"],
        "cnt": joined["cnt_2"],
    })

    out = out.sort_values(
        by=["product_name", "store_name", "cnt", "s11", "s12"],
        ascending=[True, True, True, True, True],
    ).reset_index(drop=True)

    return out
