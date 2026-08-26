import torch
import cudf


def _query_core(
    ws_sold_time_sk: torch.Tensor,
    ws_ship_hdemo_sk: torch.Tensor,
    ws_web_page_sk: torch.Tensor,
    hd_demo_sk: torch.Tensor,
    hd_dep_count: torch.Tensor,
    wp_web_page_sk: torch.Tensor,
    wp_char_count: torch.Tensor,
    td_time_sk: torch.Tensor,
    td_hour: torch.Tensor,
    ws_sold_time_valid: torch.Tensor,
    ws_ship_hdemo_valid: torch.Tensor,
    ws_web_page_valid: torch.Tensor,
    wp_char_count_valid: torch.Tensor,
    dep_count_val: int,
    wp_char_lo: int,
    wp_char_hi: int,
    am_hour_lo: int,
    am_hour_hi: int,
    pm_hour_lo: int,
    pm_hour_hi: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    hd_mask = (hd_dep_count == dep_count_val)
    hd_keys = hd_demo_sk[hd_mask]

    wp_mask = wp_char_count_valid & (wp_char_count >= wp_char_lo) & (wp_char_count <= wp_char_hi)
    wp_keys = wp_web_page_sk[wp_mask]

    am_mask = (td_hour >= am_hour_lo) & (td_hour <= am_hour_hi)
    pm_mask = (td_hour >= pm_hour_lo) & (td_hour <= pm_hour_hi)
    am_time_keys = td_time_sk[am_mask]
    pm_time_keys = td_time_sk[pm_mask]

    ws_hd_match = ws_ship_hdemo_valid & torch.isin(ws_ship_hdemo_sk, hd_keys)
    ws_wp_match = ws_web_page_valid & torch.isin(ws_web_page_sk, wp_keys)
    ws_base_mask = ws_hd_match & ws_wp_match & ws_sold_time_valid

    ws_time_filtered = ws_sold_time_sk[ws_base_mask]

    amc = torch.isin(ws_time_filtered, am_time_keys).sum()
    pmc = torch.isin(ws_time_filtered, pm_time_keys).sum()

    return amc, pmc


def _series_to_int64(series: cudf.Series, sentinel: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a cuDF series to (int64 tensor, validity bool tensor)."""
    import cupy as cp

    n = len(series)
    null_count = int(series.null_count) if hasattr(series, "null_count") else 0

    if null_count > 0:
        valid_cu = (~series.isnull()).astype("bool").to_cupy()
        filled_cu = series.fillna(sentinel).astype("int64").to_cupy()
    else:
        valid_cu = cp.ones(n, dtype=cp.bool_)
        filled_cu = series.astype("int64").to_cupy()

    vals_t = torch.as_tensor(filled_cu)
    valid_t = torch.as_tensor(valid_cu)
    return vals_t, valid_t


def run_query(
    tables: dict[str, cudf.DataFrame],
    dep_count_val: int = 6,
    wp_char_lo: int = 5000,
    wp_char_hi: int = 5200,
    am_hour_lo: int = 8,
    am_hour_hi: int = 9,
    pm_hour_lo: int = 19,
    pm_hour_hi: int = 20,
) -> cudf.DataFrame:
    """
    SQL: SELECT case when pmc=0 then null else cast(amc AS decimal(15,4))/cast(pmc AS decimal(15,4)) end am_pm_ratio
         FROM (SELECT count(*) amc FROM web_sales, household_demographics, time_dim, web_page
               WHERE ws_sold_time_sk = t_time_sk AND ws_ship_hdemo_sk = hd_demo_sk
               AND ws_web_page_sk = wp_web_page_sk AND t_hour BETWEEN 8 AND 9
               AND hd_dep_count = 6 AND wp_char_count BETWEEN 5000 AND 5200) at_,
              (SELECT count(*) pmc FROM web_sales, household_demographics, time_dim, web_page
               WHERE ws_sold_time_sk = t_time_sk AND ws_ship_hdemo_sk = hd_demo_sk
               AND ws_web_page_sk = wp_web_page_sk AND t_hour BETWEEN 19 AND 20
               AND hd_dep_count = 6 AND wp_char_count BETWEEN 5000 AND 5200) pt
         ORDER BY am_pm_ratio LIMIT 100;
    Description: Computes the ratio of AM (8-9) to PM (19-20) web sales counts under filtered demographic and webpage criteria.
    Params:
      dep_count_val (int): household dep_count filter.
      wp_char_lo/wp_char_hi (int): web_page char_count range.
      am_hour_lo/am_hour_hi (int): AM hour range.
      pm_hour_lo/pm_hour_hi (int): PM hour range.
    """
    df_ws = tables["web_sales"]
    df_hd = tables["household_demographics"]
    df_wp = tables["web_page"]
    df_td = tables["time_dim"]

    ws_sold_time_sk_t, ws_sold_time_valid_t = _series_to_int64(df_ws["ws_sold_time_sk"])
    ws_ship_hdemo_sk_t, ws_ship_hdemo_valid_t = _series_to_int64(df_ws["ws_ship_hdemo_sk"])
    ws_web_page_sk_t, ws_web_page_valid_t = _series_to_int64(df_ws["ws_web_page_sk"])

    hd_demo_sk_t, _ = _series_to_int64(df_hd["hd_demo_sk"])
    hd_dep_count_t, _ = _series_to_int64(df_hd["hd_dep_count"])

    wp_web_page_sk_t, _ = _series_to_int64(df_wp["wp_web_page_sk"])
    wp_char_count_t, wp_char_count_valid_t = _series_to_int64(df_wp["wp_char_count"])

    td_time_sk_t, _ = _series_to_int64(df_td["t_time_sk"])
    td_hour_t, _ = _series_to_int64(df_td["t_hour"])

    amc_t, pmc_t = _query_core(
        ws_sold_time_sk_t,
        ws_ship_hdemo_sk_t,
        ws_web_page_sk_t,
        hd_demo_sk_t,
        hd_dep_count_t,
        wp_web_page_sk_t,
        wp_char_count_t,
        td_time_sk_t,
        td_hour_t,
        ws_sold_time_valid_t,
        ws_ship_hdemo_valid_t,
        ws_web_page_valid_t,
        wp_char_count_valid_t,
        dep_count_val,
        wp_char_lo,
        wp_char_hi,
        am_hour_lo,
        am_hour_hi,
        pm_hour_lo,
        pm_hour_hi,
    )

    amc = int(amc_t.item())
    pmc = int(pmc_t.item())

    if pmc == 0:
        ratio_val = float("nan")
    else:
        ratio_val = float(amc) / float(pmc)

    return cudf.DataFrame({"am_pm_ratio": cudf.Series([ratio_val], dtype="float64")})
