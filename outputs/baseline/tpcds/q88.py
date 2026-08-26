import torch
import cudf


def _query_core(
    ss_sold_time_sk: torch.Tensor,
    ss_hdemo_sk: torch.Tensor,
    ss_store_sk: torch.Tensor,
    hd_demo_sk: torch.Tensor,
    hd_dep_count: torch.Tensor,
    hd_vehicle_count: torch.Tensor,
    t_time_sk: torch.Tensor,
    t_hour: torch.Tensor,
    t_minute: torch.Tensor,
    s_store_sk: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    # Build set of valid hdemo keys via OR of three (dep_count, vehicle_count) conditions
    hd_mask = (
        ((hd_dep_count == 4) & (hd_vehicle_count <= 6))
        | ((hd_dep_count == 2) & (hd_vehicle_count <= 4))
        | ((hd_dep_count == 0) & (hd_vehicle_count <= 2))
    )
    valid_hdemo = hd_demo_sk[hd_mask]

    # Filter store_sales by hdemo and store membership
    base_mask = torch.isin(ss_hdemo_sk, valid_hdemo) & torch.isin(
        ss_store_sk, s_store_sk
    )
    ss_time = ss_sold_time_sk[base_mask]

    def cnt(hour: int, m_lo: int, m_hi: int) -> torch.Tensor:
        tmask = (t_hour == hour) & (t_minute >= m_lo) & (t_minute < m_hi)
        valid_t = t_time_sk[tmask]
        if valid_t.numel() == 0 or ss_time.numel() == 0:
            return torch.zeros((), dtype=torch.int64, device=ss_time.device)
        return torch.sum(torch.isin(ss_time, valid_t).to(torch.int64))

    return (
        cnt(8, 30, 60),
        cnt(9, 0, 30),
        cnt(9, 30, 60),
        cnt(10, 0, 30),
        cnt(10, 30, 60),
        cnt(11, 0, 30),
        cnt(11, 30, 60),
        cnt(12, 0, 30),
    )


def _to_i64(s: cudf.Series) -> torch.Tensor:
    return torch.as_tensor(s.fillna(0).astype("int64").to_cupy())


def run_query(
    tables: dict[str, cudf.DataFrame],
    store_name: str = "ese",
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q88 - Eight count(*) subqueries over store_sales joined with
         household_demographics, time_dim, store, each filtered by a different
         half-hour time bucket (8:30-9 ... 12-12:30) for store name 'ese'.
    Description: Computes counts for each of 8 half-hour time buckets.
    Params:
      store_name (str): store name filter literal (default 'ese').
    """
    df_store_sales = tables["store_sales"]
    df_hd = tables["household_demographics"]
    df_time = tables["time_dim"]
    df_store = tables["store"]

    store_f = df_store[df_store["s_store_name"] == store_name]

    ss_time_t = _to_i64(df_store_sales["ss_sold_time_sk"])
    ss_hdemo_t = _to_i64(df_store_sales["ss_hdemo_sk"])
    ss_store_t = _to_i64(df_store_sales["ss_store_sk"])

    hd_demo_t = _to_i64(df_hd["hd_demo_sk"])
    hd_dep_t = _to_i64(df_hd["hd_dep_count"])
    hd_veh_t = _to_i64(df_hd["hd_vehicle_count"])

    t_sk_t = _to_i64(df_time["t_time_sk"])
    t_hour_t = _to_i64(df_time["t_hour"])
    t_min_t = _to_i64(df_time["t_minute"])

    s_sk_t = _to_i64(store_f["s_store_sk"])

    c0, c1, c2, c3, c4, c5, c6, c7 = _query_core(
        ss_time_t,
        ss_hdemo_t,
        ss_store_t,
        hd_demo_t,
        hd_dep_t,
        hd_veh_t,
        t_sk_t,
        t_hour_t,
        t_min_t,
        s_sk_t,
    )

    return cudf.DataFrame(
        {
            "h8_30_to_9": cudf.Series([int(c0.item())], dtype="int64"),
            "h9_to_9_30": cudf.Series([int(c1.item())], dtype="int64"),
            "h9_30_to_10": cudf.Series([int(c2.item())], dtype="int64"),
            "h10_to_10_30": cudf.Series([int(c3.item())], dtype="int64"),
            "h10_30_to_11": cudf.Series([int(c4.item())], dtype="int64"),
            "h11_to_11_30": cudf.Series([int(c5.item())], dtype="int64"),
            "h11_30_to_12": cudf.Series([int(c6.item())], dtype="int64"),
            "h12_to_12_30": cudf.Series([int(c7.item())], dtype="int64"),
        }
    )
