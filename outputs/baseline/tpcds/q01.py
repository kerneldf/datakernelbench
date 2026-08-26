import torch
import cudf


def _query_core(
    sr_returned_date_sk: torch.Tensor,
    sr_customer_sk: torch.Tensor,
    sr_store_sk: torch.Tensor,
    sr_return_amt: torch.Tensor,
    d_date_sk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build the customer_total_return CTE:
    - Semi-join store_returns to date_dim (year-filtered) on sr_returned_date_sk = d_date_sk.
    - Group by (customer_sk, store_sk) summing return_amt.
    """
    if sr_returned_date_sk.numel() == 0 or d_date_sk.numel() == 0:
        empty_i = torch.empty(0, dtype=torch.int64, device=sr_returned_date_sk.device)
        empty_f = torch.empty(0, dtype=torch.float64, device=sr_returned_date_sk.device)
        return empty_i, empty_i, empty_f

    sorted_dates, _ = torch.sort(d_date_sk)
    idx = torch.searchsorted(sorted_dates, sr_returned_date_sk)
    idx_clamped = torch.clamp(idx, max=sorted_dates.numel() - 1)
    mask = sorted_dates[idx_clamped] == sr_returned_date_sk

    cust = sr_customer_sk[mask]
    store = sr_store_sk[mask]
    amt = sr_return_amt[mask]

    if store.numel() == 0:
        empty_i = torch.empty(0, dtype=torch.int64, device=cust.device)
        empty_f = torch.empty(0, dtype=torch.float64, device=amt.device)
        return empty_i, empty_i, empty_f

    store_max = int(store.max().item()) + 1
    K = store_max + 1
    key = cust.to(torch.int64) * K + store.to(torch.int64)

    uniq_key, inverse = torch.unique(key, return_inverse=True)
    sums = torch.zeros(uniq_key.numel(), dtype=torch.float64, device=amt.device)
    sums.scatter_add_(0, inverse, amt.to(torch.float64))

    ctr_store = uniq_key % K
    ctr_cust = uniq_key // K
    return ctr_cust, ctr_store, sums


def _filter_core(
    ctr_customer_sk: torch.Tensor,
    ctr_store_sk: torch.Tensor,
    ctr_total_return: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep rows where ctr_total_return > 1.2 * avg(ctr_total_return) over same store."""
    if ctr_store_sk.numel() == 0:
        return (
            torch.empty(0, dtype=ctr_customer_sk.dtype, device=ctr_customer_sk.device),
            torch.empty(0, dtype=ctr_store_sk.dtype, device=ctr_store_sk.device),
        )

    uniq_store, inverse = torch.unique(ctr_store_sk, return_inverse=True)
    sums = torch.zeros(uniq_store.numel(), dtype=torch.float64, device=ctr_total_return.device)
    counts = torch.zeros(uniq_store.numel(), dtype=torch.float64, device=ctr_total_return.device)
    sums.scatter_add_(0, inverse, ctr_total_return.to(torch.float64))
    counts.scatter_add_(0, inverse, torch.ones_like(ctr_total_return, dtype=torch.float64))
    avgs = sums / counts
    threshold = avgs * 1.2
    row_threshold = threshold[inverse]

    mask = ctr_total_return.to(torch.float64) > row_threshold
    return ctr_customer_sk[mask], ctr_store_sk[mask]


def run_query(tables: dict[str, cudf.DataFrame], year_val: int = 2000, state_val: str = "TN") -> cudf.DataFrame:
    """
    SQL:
        WITH customer_total_return AS (
            SELECT sr_customer_sk AS ctr_customer_sk,
                   sr_store_sk AS ctr_store_sk,
                   sum(sr_return_amt) AS ctr_total_return
            FROM store_returns, date_dim
            WHERE sr_returned_date_sk = d_date_sk AND d_year = 2000
            GROUP BY sr_customer_sk, sr_store_sk)
        SELECT c_customer_id
        FROM customer_total_return ctr1, store, customer
        WHERE ctr1.ctr_total_return > (
                SELECT avg(ctr_total_return)*1.2
                FROM customer_total_return ctr2
                WHERE ctr1.ctr_store_sk = ctr2.ctr_store_sk)
          AND s_store_sk = ctr1.ctr_store_sk
          AND s_state = 'TN'
          AND ctr1.ctr_customer_sk = c_customer_sk
        ORDER BY c_customer_id LIMIT 100;
    Description: TPC-DS Q1. Customers whose total store-return amount in `year_val`
                 exceeds 1.2x the per-store average, restricted to stores in `state_val`.
    Params:
        year_val (int): year filter for date_dim.
        state_val (str): state filter for store.
    """
    df_store_returns = tables["store_returns"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_customer = tables["customer"]

    # Filter date_dim by year
    dd_filt = df_date_dim[df_date_dim["d_year"] == year_val]

    # Drop store_returns rows missing required keys
    sr = df_store_returns.dropna(subset=["sr_returned_date_sk", "sr_customer_sk", "sr_store_sk"])

    sr_returned_date_sk_t = torch.as_tensor(sr["sr_returned_date_sk"].astype("int64").to_cupy())
    sr_customer_sk_t = torch.as_tensor(sr["sr_customer_sk"].astype("int64").to_cupy())
    sr_store_sk_t = torch.as_tensor(sr["sr_store_sk"].astype("int64").to_cupy())
    sr_return_amt_t = torch.as_tensor(
        sr["sr_return_amt"].fillna(0).astype("float64").to_cupy(), dtype=torch.float64
    )
    d_date_sk_t = torch.as_tensor(dd_filt["d_date_sk"].astype("int64").to_cupy())

    ctr_cust_t, ctr_store_t, ctr_total_t = _query_core(
        sr_returned_date_sk_t,
        sr_customer_sk_t,
        sr_store_sk_t,
        sr_return_amt_t,
        d_date_sk_t,
    )

    # Compute per-store avg threshold over the FULL CTE first
    kept_cust_t, kept_store_t = _filter_core(ctr_cust_t, ctr_store_t, ctr_total_t)

    if kept_cust_t.numel() == 0:
        return cudf.DataFrame({"c_customer_id": cudf.Series([], dtype="object")})

    # Restrict by store state via cuDF merge
    store_filt = df_store[df_store["s_state"] == state_val][["s_store_sk"]]
    kept_df = cudf.DataFrame({
        "ctr_customer_sk": cudf.Series(kept_cust_t.cpu().numpy()).astype("int64"),
        "ctr_store_sk": cudf.Series(kept_store_t.cpu().numpy()).astype("int64"),
    })
    store_filt = store_filt.astype({"s_store_sk": "int64"})
    after_store = kept_df.merge(store_filt, left_on="ctr_store_sk", right_on="s_store_sk")

    if len(after_store) == 0:
        return cudf.DataFrame({"c_customer_id": cudf.Series([], dtype="object")})

    cust_df = df_customer[["c_customer_sk", "c_customer_id"]].dropna(subset=["c_customer_sk"])
    cust_df = cust_df.astype({"c_customer_sk": "int64"})
    joined = after_store.merge(cust_df, left_on="ctr_customer_sk", right_on="c_customer_sk")

    result = (
        joined[["c_customer_id"]]
        .sort_values("c_customer_id")
        .head(100)
        .reset_index(drop=True)
    )
    return result
