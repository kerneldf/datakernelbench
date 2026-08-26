import torch
import cudf


def _query_core(
    ss_quantity: torch.Tensor,
    ss_list_price: torch.Tensor,
    ss_coupon_amt: torch.Tensor,
    ss_wholesale_cost: torch.Tensor,
    q_lo: int,
    q_hi: int,
    lp_lo: float,
    lp_hi: float,
    ca_lo: float,
    ca_hi: float,
    wc_lo: float,
    wc_hi: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_mask = (ss_quantity >= q_lo) & (ss_quantity <= q_hi)
    pred_mask = (
        ((ss_list_price >= lp_lo) & (ss_list_price <= lp_hi))
        | ((ss_coupon_amt >= ca_lo) & (ss_coupon_amt <= ca_hi))
        | ((ss_wholesale_cost >= wc_lo) & (ss_wholesale_cost <= wc_hi))
    )
    mask = q_mask & pred_mask
    lp = ss_list_price[mask]
    # Drop NaNs for avg/count semantics (SQL ignores NULLs)
    valid = ~torch.isnan(lp)
    lp_valid = lp[valid]
    cnt = torch.tensor(lp_valid.numel(), dtype=torch.int64, device=lp.device)
    if lp_valid.numel() > 0:
        avg = torch.mean(lp_valid)
        cntd = torch.tensor(
            torch.unique(lp_valid).numel(), dtype=torch.int64, device=lp.device
        )
    else:
        avg = torch.tensor(float("nan"), dtype=torch.float64, device=lp.device)
        cntd = torch.tensor(0, dtype=torch.int64, device=lp.device)
    return avg, cnt, cntd


def run_query(
    tables: dict[str, cudf.DataFrame],
    b1_q_lo: int = 0, b1_q_hi: int = 5,
    b1_lp_lo: float = 8.0, b1_lp_hi: float = 18.0,
    b1_ca_lo: float = 459.0, b1_ca_hi: float = 1459.0,
    b1_wc_lo: float = 57.0, b1_wc_hi: float = 77.0,
    b2_q_lo: int = 6, b2_q_hi: int = 10,
    b2_lp_lo: float = 90.0, b2_lp_hi: float = 100.0,
    b2_ca_lo: float = 2323.0, b2_ca_hi: float = 3323.0,
    b2_wc_lo: float = 31.0, b2_wc_hi: float = 51.0,
    b3_q_lo: int = 11, b3_q_hi: int = 15,
    b3_lp_lo: float = 142.0, b3_lp_hi: float = 152.0,
    b3_ca_lo: float = 12214.0, b3_ca_hi: float = 13214.0,
    b3_wc_lo: float = 79.0, b3_wc_hi: float = 99.0,
    b4_q_lo: int = 16, b4_q_hi: int = 20,
    b4_lp_lo: float = 135.0, b4_lp_hi: float = 145.0,
    b4_ca_lo: float = 6071.0, b4_ca_hi: float = 7071.0,
    b4_wc_lo: float = 38.0, b4_wc_hi: float = 58.0,
    b5_q_lo: int = 21, b5_q_hi: int = 25,
    b5_lp_lo: float = 122.0, b5_lp_hi: float = 132.0,
    b5_ca_lo: float = 836.0, b5_ca_hi: float = 1836.0,
    b5_wc_lo: float = 17.0, b5_wc_hi: float = 37.0,
    b6_q_lo: int = 26, b6_q_hi: int = 30,
    b6_lp_lo: float = 154.0, b6_lp_hi: float = 164.0,
    b6_ca_lo: float = 7326.0, b6_ca_hi: float = 8326.0,
    b6_wc_lo: float = 7.0, b6_wc_hi: float = 27.0,
) -> cudf.DataFrame:
    """
    SQL: SELECT * FROM (six bucket subqueries B1..B6 over store_sales) cross-joined LIMIT 100;
    Description: Computes avg(ss_list_price), count(ss_list_price), count(distinct ss_list_price)
                 for six different ss_quantity ranges combined with disjunctive predicates over
                 list price, coupon amount, and wholesale cost. Returns a single row.
    Params: per-bucket numeric range bounds for quantity, list_price, coupon_amt, wholesale_cost.
    """
    df = tables["store_sales"]

    qty_t = torch.as_tensor(df["ss_quantity"].astype("int32").to_cupy())
    lp_t = torch.as_tensor(df["ss_list_price"].astype("float64").to_cupy(), dtype=torch.float64)
    ca_t = torch.as_tensor(df["ss_coupon_amt"].astype("float64").to_cupy(), dtype=torch.float64)
    wc_t = torch.as_tensor(df["ss_wholesale_cost"].astype("float64").to_cupy(), dtype=torch.float64)

    buckets = [
        (b1_q_lo, b1_q_hi, b1_lp_lo, b1_lp_hi, b1_ca_lo, b1_ca_hi, b1_wc_lo, b1_wc_hi),
        (b2_q_lo, b2_q_hi, b2_lp_lo, b2_lp_hi, b2_ca_lo, b2_ca_hi, b2_wc_lo, b2_wc_hi),
        (b3_q_lo, b3_q_hi, b3_lp_lo, b3_lp_hi, b3_ca_lo, b3_ca_hi, b3_wc_lo, b3_wc_hi),
        (b4_q_lo, b4_q_hi, b4_lp_lo, b4_lp_hi, b4_ca_lo, b4_ca_hi, b4_wc_lo, b4_wc_hi),
        (b5_q_lo, b5_q_hi, b5_lp_lo, b5_lp_hi, b5_ca_lo, b5_ca_hi, b5_wc_lo, b5_wc_hi),
        (b6_q_lo, b6_q_hi, b6_lp_lo, b6_lp_hi, b6_ca_lo, b6_ca_hi, b6_wc_lo, b6_wc_hi),
    ]

    out = {}
    for i, params in enumerate(buckets, start=1):
        avg, cnt, cntd = _query_core(qty_t, lp_t, ca_t, wc_t, *params)
        out[f"B{i}_LP"] = cudf.Series([float(avg.item())], dtype="float64")
        out[f"B{i}_CNT"] = cudf.Series([int(cnt.item())], dtype="int64")
        out[f"B{i}_CNTD"] = cudf.Series([int(cntd.item())], dtype="int64")

    cols = [
        "B1_LP", "B1_CNT", "B1_CNTD",
        "B2_LP", "B2_CNT", "B2_CNTD",
        "B3_LP", "B3_CNT", "B3_CNTD",
        "B4_LP", "B4_CNT", "B4_CNTD",
        "B5_LP", "B5_CNT", "B5_CNTD",
        "B6_LP", "B6_CNT", "B6_CNTD",
    ]
    return cudf.DataFrame({c: out[c] for c in cols})
