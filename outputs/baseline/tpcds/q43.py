import torch
import cudf

def _query_core(
    store_idx: torch.Tensor,
    day_idx: torch.Tensor,
    ss_sales_price: torch.Tensor,
    n_stores: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Aggregate sales by (store_idx, day_of_week) into a (n_stores, 7) matrix.
    day_idx: 0=Sunday, 1=Monday, ..., 6=Saturday
    Returns: (unique_store_indices, sums_matrix [n_unique, 7])
    """
    # Flat index: store_idx * 7 + day_idx
    flat_idx = store_idx.to(torch.int64) * 7 + day_idx.to(torch.int64)
    bucket_sums = torch.zeros(n_stores * 7, dtype=ss_sales_price.dtype, device=ss_sales_price.device)
    bucket_sums.scatter_add_(0, flat_idx, ss_sales_price)
    sums_matrix = bucket_sums.view(n_stores, 7)

    # Determine which stores actually had any sales
    counts = torch.zeros(n_stores, dtype=torch.int64, device=ss_sales_price.device)
    ones = torch.ones_like(store_idx, dtype=torch.int64)
    counts.scatter_add_(0, store_idx.to(torch.int64), ones)
    present_mask = counts > 0
    present_stores = torch.nonzero(present_mask, as_tuple=False).flatten()
    present_sums = sums_matrix[present_stores]
    return present_stores, present_sums


def run_query(
    tables: dict[str, cudf.DataFrame],
    gmt_offset_val: float = -5.0,
    year_val: int = 2000,
    limit_val: int = 100,
) -> cudf.DataFrame:
    """
    SQL: SELECT s_store_name, s_store_id, sum(CASE WHEN d_day_name='Sunday' THEN ss_sales_price END) sun_sales, ...
         FROM date_dim, store_sales, store
         WHERE d_date_sk = ss_sold_date_sk AND s_store_sk = ss_store_sk
           AND s_gmt_offset = -5 AND d_year = 2000
         GROUP BY s_store_name, s_store_id
         ORDER BY s_store_name, s_store_id, sun_sales, mon_sales, tue_sales, wed_sales, thu_sales, fri_sales, sat_sales
         LIMIT 100;
    Description: Pivots store sales by day-of-week per store for year 2000 in stores with gmt_offset = -5.
    Params:
      gmt_offset_val (float): GMT offset filter for stores.
      year_val (int): Year filter for date_dim.
      limit_val (int): Row limit for output.
    """
    df_date_dim = tables["date_dim"]
    df_store_sales = tables["store_sales"]
    df_store = tables["store"]

    # Filter date_dim by year
    dd = df_date_dim[df_date_dim["d_year"] == year_val][["d_date_sk", "d_day_name"]]

    # Filter stores by gmt offset
    st = df_store[df_store["s_gmt_offset"] == gmt_offset_val][
        ["s_store_sk", "s_store_name", "s_store_id"]
    ].reset_index(drop=True)

    if len(st) == 0:
        return cudf.DataFrame({
            "s_store_name": cudf.Series([], dtype="object"),
            "s_store_id": cudf.Series([], dtype="object"),
            "sun_sales": cudf.Series([], dtype="float64"),
            "mon_sales": cudf.Series([], dtype="float64"),
            "tue_sales": cudf.Series([], dtype="float64"),
            "wed_sales": cudf.Series([], dtype="float64"),
            "thu_sales": cudf.Series([], dtype="float64"),
            "fri_sales": cudf.Series([], dtype="float64"),
            "sat_sales": cudf.Series([], dtype="float64"),
        })

    # Assign a contiguous store_idx [0..n_stores-1]
    st = st.reset_index(drop=True)
    st["store_idx"] = cudf.Series(range(len(st)), dtype="int32")

    # Map day_name -> integer 0..6 (Sunday..Saturday)
    day_map = {
        "Sunday": 0, "Monday": 1, "Tuesday": 2, "Wednesday": 3,
        "Thursday": 4, "Friday": 5, "Saturday": 6,
    }
    dd = dd.copy()
    day_idx_series = cudf.Series([-1] * len(dd), dtype="int32").reset_index(drop=True)
    dn = dd["d_day_name"].reset_index(drop=True)
    dd = dd.reset_index(drop=True)
    for name, val in day_map.items():
        mask = (dn == name).fillna(False)
        day_idx_series[mask] = val
    dd["day_idx"] = day_idx_series
    dd = dd[dd["day_idx"] >= 0]

    # Join store_sales with filtered date_dim and filtered stores
    ss = df_store_sales[["ss_sold_date_sk", "ss_store_sk", "ss_sales_price"]]
    j1 = ss.merge(dd, left_on="ss_sold_date_sk", right_on="d_date_sk")
    j2 = j1.merge(st, left_on="ss_store_sk", right_on="s_store_sk")

    if len(j2) == 0:
        return cudf.DataFrame({
            "s_store_name": cudf.Series([], dtype="object"),
            "s_store_id": cudf.Series([], dtype="object"),
            "sun_sales": cudf.Series([], dtype="float64"),
            "mon_sales": cudf.Series([], dtype="float64"),
            "tue_sales": cudf.Series([], dtype="float64"),
            "wed_sales": cudf.Series([], dtype="float64"),
            "thu_sales": cudf.Series([], dtype="float64"),
            "fri_sales": cudf.Series([], dtype="float64"),
            "sat_sales": cudf.Series([], dtype="float64"),
        })

    # Fill NaN sales prices with 0 so they don't poison the sum
    sales = j2["ss_sales_price"].fillna(0).astype("float64")

    store_idx_t = torch.as_tensor(j2["store_idx"].to_cupy(), dtype=torch.int32)
    day_idx_t = torch.as_tensor(j2["day_idx"].to_cupy(), dtype=torch.int32)
    sales_t = torch.as_tensor(sales.to_cupy(), dtype=torch.float64)

    n_stores = int(len(st))
    present_stores_t, sums_t = _query_core(store_idx_t, day_idx_t, sales_t, n_stores)

    # Build result frame: gather names/ids by present_stores
    present_stores_cudf = cudf.Series(present_stores_t.cpu().numpy()).astype("int32")
    st_present = st.set_index("store_idx").loc[present_stores_cudf].reset_index(drop=True)

    sun = sums_t[:, 0].cpu().numpy()
    mon = sums_t[:, 1].cpu().numpy()
    tue = sums_t[:, 2].cpu().numpy()
    wed = sums_t[:, 3].cpu().numpy()
    thu = sums_t[:, 4].cpu().numpy()
    fri = sums_t[:, 5].cpu().numpy()
    sat = sums_t[:, 6].cpu().numpy()

    result = cudf.DataFrame({
        "s_store_name": st_present["s_store_name"].reset_index(drop=True),
        "s_store_id": st_present["s_store_id"].reset_index(drop=True),
        "sun_sales": cudf.Series(sun),
        "mon_sales": cudf.Series(mon),
        "tue_sales": cudf.Series(tue),
        "wed_sales": cudf.Series(wed),
        "thu_sales": cudf.Series(thu),
        "fri_sales": cudf.Series(fri),
        "sat_sales": cudf.Series(sat),
    })

    result = result.sort_values(
        by=[
            "s_store_name", "s_store_id",
            "sun_sales", "mon_sales", "tue_sales",
            "wed_sales", "thu_sales", "fri_sales", "sat_sales",
        ],
        ascending=True,
    ).head(limit_val).reset_index(drop=True)

    return result
