import torch
import cudf
import pandas as pd
import numpy as np


def _query_core(
    ss_sold_time_sk: torch.Tensor,
    ss_hdemo_sk: torch.Tensor,
    ss_store_sk: torch.Tensor,
    td_keys: torch.Tensor,
    hd_keys: torch.Tensor,
    st_keys: torch.Tensor,
) -> torch.Tensor:
    mask_time = torch.isin(ss_sold_time_sk, td_keys)
    mask_hdemo = torch.isin(ss_hdemo_sk, hd_keys)
    mask_store = torch.isin(ss_store_sk, st_keys)
    final_mask = mask_time & mask_hdemo & mask_store
    return final_mask.sum().to(torch.int64).reshape(1)


def run_query(
    tables: dict[str, cudf.DataFrame],
    t_hour_val: int = 20,
    t_minute_lo: int = 30,
    hd_dep_count_val: int = 7,
    s_store_name_val: str = "ese",
) -> cudf.DataFrame:
    """
    SQL: SELECT count(*) FROM store_sales, household_demographics, time_dim, store
         WHERE ss_sold_time_sk = time_dim.t_time_sk
           AND ss_hdemo_sk = household_demographics.hd_demo_sk
           AND ss_store_sk = s_store_sk
           AND time_dim.t_hour = 20
           AND time_dim.t_minute >= 30
           AND household_demographics.hd_dep_count = 7
           AND store.s_store_name = 'ese'
         ORDER BY count(*) LIMIT 100;
    Description: Counts store_sales rows joined to filtered time_dim, household_demographics, and store dimensions.
    Params:
        t_hour_val (int): hour filter for time_dim.
        t_minute_lo (int): minimum minute filter for time_dim.
        hd_dep_count_val (int): household dependent count filter.
        s_store_name_val (str): store name filter.
    """
    # Convert to pandas eagerly to avoid any cudf->arrow path that has been crashing
    pdf_store_sales = tables["store_sales"][
        ["ss_sold_time_sk", "ss_hdemo_sk", "ss_store_sk"]
    ].to_pandas()
    pdf_time_dim = tables["time_dim"][["t_time_sk", "t_hour", "t_minute"]].to_pandas()
    pdf_hd = tables["household_demographics"][["hd_demo_sk", "hd_dep_count"]].to_pandas()
    pdf_store = tables["store"][["s_store_sk", "s_store_name"]].to_pandas()

    # Filter dim tables
    td_filt = pdf_time_dim[
        (pdf_time_dim["t_hour"] == t_hour_val)
        & (pdf_time_dim["t_minute"] >= t_minute_lo)
    ].dropna(subset=["t_time_sk"])
    hd_filt = pdf_hd[pdf_hd["hd_dep_count"] == hd_dep_count_val].dropna(
        subset=["hd_demo_sk"]
    )
    st_filt = pdf_store[pdf_store["s_store_name"] == s_store_name_val].dropna(
        subset=["s_store_sk"]
    )

    ss_filt = pdf_store_sales.dropna(
        subset=["ss_sold_time_sk", "ss_hdemo_sk", "ss_store_sk"]
    )

    # Convert to torch tensors (CPU is fine; move to CUDA if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _to_t(arr) -> torch.Tensor:
        a = np.asarray(arr, dtype=np.int64)
        if a.size == 0:
            return torch.empty(0, dtype=torch.int64, device=device)
        return torch.as_tensor(a, dtype=torch.int64).to(device)

    ss_time_t = _to_t(ss_filt["ss_sold_time_sk"].values)
    ss_hdemo_t = _to_t(ss_filt["ss_hdemo_sk"].values)
    ss_store_t = _to_t(ss_filt["ss_store_sk"].values)
    td_t = _to_t(td_filt["t_time_sk"].values)
    hd_t = _to_t(hd_filt["hd_demo_sk"].values)
    st_t = _to_t(st_filt["s_store_sk"].values)

    if (
        ss_time_t.numel() == 0
        or td_t.numel() == 0
        or hd_t.numel() == 0
        or st_t.numel() == 0
    ):
        cnt_val = 0
    else:
        cnt_t = _query_core(ss_time_t, ss_hdemo_t, ss_store_t, td_t, hd_t, st_t)
        cnt_val = int(cnt_t.item())

    pdf = pd.DataFrame({"count(*)": np.array([cnt_val], dtype=np.int64)})
    return cudf.DataFrame.from_pandas(pdf)
