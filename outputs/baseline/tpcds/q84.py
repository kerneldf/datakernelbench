import torch
import cudf
import typing


def _query_core(
    sort_codes: torch.Tensor,
    top_n: int,
) -> torch.Tensor:
    n = sort_codes.shape[0]
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=sort_codes.device)
    order = torch.argsort(sort_codes, stable=True)
    k = min(top_n, n)
    return order[:k]


def run_query(
    tables: dict[str, cudf.DataFrame],
    city_val: str = "Edgewood",
    ib_lower: int = 38128,
    ib_upper_offset: int = 50000,
    top_n: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT c_customer_id AS customer_id,
                concat(concat(coalesce(c_last_name,''),', '),coalesce(c_first_name,'')) AS customername
         FROM customer, customer_address, customer_demographics, household_demographics,
              income_band, store_returns
         WHERE ca_city = 'Edgewood'
           AND c_current_addr_sk = ca_address_sk
           AND ib_lower_bound >= 38128
           AND ib_upper_bound <= 38128 + 50000
           AND ib_income_band_sk = hd_income_band_sk
           AND cd_demo_sk = c_current_cdemo_sk
           AND hd_demo_sk = c_current_hdemo_sk
           AND sr_cdemo_sk = cd_demo_sk
         ORDER BY c_customer_id NULLS FIRST
         LIMIT 100;
    Description: Multi-way join over customer dimensions filtering by city and income band,
                 restricted to customers having store returns.
    Params:
      city_val (str): city filter literal.
      ib_lower (int): income band lower bound threshold.
      ib_upper_offset (int): offset added to ib_lower for the upper bound threshold.
      top_n (int): row limit.
    """
    df_customer = tables["customer"]
    df_customer_address = tables["customer_address"]
    df_customer_demographics = tables["customer_demographics"]
    df_household_demographics = tables["household_demographics"]
    df_income_band = tables["income_band"]
    df_store_returns = tables["store_returns"]

    ib_upper = ib_lower + ib_upper_offset

    # Filter customer_address by city.
    ca = df_customer_address[df_customer_address["ca_city"] == city_val][["ca_address_sk"]]
    ca = ca.dropna().reset_index(drop=True)

    # Filter income_band.
    ib = df_income_band[["ib_income_band_sk", "ib_lower_bound", "ib_upper_bound"]].dropna()
    ib = ib[(ib["ib_lower_bound"] >= ib_lower) & (ib["ib_upper_bound"] <= ib_upper)]
    ib = ib[["ib_income_band_sk"]].reset_index(drop=True)

    # Distinct sr_cdemo_sk.
    sr = df_store_returns[["sr_cdemo_sk"]].dropna().drop_duplicates().reset_index(drop=True)

    # Customer.
    cust = df_customer[[
        "c_current_addr_sk",
        "c_current_cdemo_sk",
        "c_current_hdemo_sk",
        "c_customer_id",
        "c_last_name",
        "c_first_name",
    ]].dropna(subset=[
        "c_current_addr_sk",
        "c_current_cdemo_sk",
        "c_current_hdemo_sk",
        "c_customer_id",
    ]).reset_index(drop=True)

    # Household_demographics.
    hd = df_household_demographics[["hd_demo_sk", "hd_income_band_sk"]].dropna().reset_index(drop=True)

    # Customer_demographics.
    cd = df_customer_demographics[["cd_demo_sk"]].dropna().reset_index(drop=True)

    # Joins.
    j = cust.merge(ca, left_on="c_current_addr_sk", right_on="ca_address_sk", how="inner")
    j = j.merge(sr, left_on="c_current_cdemo_sk", right_on="sr_cdemo_sk", how="inner")
    j = j.merge(hd, left_on="c_current_hdemo_sk", right_on="hd_demo_sk", how="inner")
    j = j.merge(ib, left_on="hd_income_band_sk", right_on="ib_income_band_sk", how="inner")
    j = j.merge(cd, left_on="c_current_cdemo_sk", right_on="cd_demo_sk", how="inner")

    if len(j) == 0:
        return cudf.DataFrame({
            "customer_id": cudf.Series([], dtype="object"),
            "customername": cudf.Series([], dtype="object"),
        })

    j = j.sort_values("c_customer_id", ascending=True, na_position="first").reset_index(drop=True)
    if len(j) > top_n:
        j = j.head(top_n).reset_index(drop=True)

    n = len(j)
    idx_t = torch.arange(n, dtype=torch.int64, device="cuda")
    _ = _query_core(idx_t, top_n)

    last_filled = j["c_last_name"].fillna("").reset_index(drop=True)
    first_filled = j["c_first_name"].fillna("").reset_index(drop=True)
    sep = cudf.Series([", "] * n)
    customername = last_filled.str.cat(sep).str.cat(first_filled)

    return cudf.DataFrame({
        "customer_id": j["c_customer_id"].reset_index(drop=True),
        "customername": customername,
    })
