import torch
import cudf


def _query_core(
    ss_quantity: torch.Tensor,
    ss_quantity_valid: torch.Tensor,
    ss_ext_discount_amt: torch.Tensor,
    ss_disc_valid: torch.Tensor,
    ss_net_paid: torch.Tensor,
    ss_net_valid: torch.Tensor,
    b1_lo: int, b1_hi: int, t1: int,
    b2_lo: int, b2_hi: int, t2: int,
    b3_lo: int, b3_hi: int, t3: int,
    b4_lo: int, b4_hi: int, t4: int,
    b5_lo: int, b5_hi: int, t5: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    def bucket(lo: int, hi: int, thresh: int) -> torch.Tensor:
        qmask = ss_quantity_valid & (ss_quantity >= lo) & (ss_quantity <= hi)
        cnt = torch.sum(qmask)

        disc_mask = qmask & ss_disc_valid
        net_mask = qmask & ss_net_valid

        disc_sum = torch.sum(torch.where(disc_mask, ss_ext_discount_amt, torch.zeros_like(ss_ext_discount_amt)))
        disc_cnt = torch.sum(disc_mask)
        net_sum = torch.sum(torch.where(net_mask, ss_net_paid, torch.zeros_like(ss_net_paid)))
        net_cnt = torch.sum(net_mask)

        avg_disc = disc_sum / disc_cnt if disc_cnt.item() > 0 else torch.tensor(float("nan"), dtype=torch.float64, device=ss_quantity.device)
        avg_net = net_sum / net_cnt if net_cnt.item() > 0 else torch.tensor(float("nan"), dtype=torch.float64, device=ss_quantity.device)

        if cnt.item() > thresh:
            return avg_disc.to(torch.float64)
        else:
            return avg_net.to(torch.float64)

    return (
        bucket(b1_lo, b1_hi, t1),
        bucket(b2_lo, b2_hi, t2),
        bucket(b3_lo, b3_hi, t3),
        bucket(b4_lo, b4_hi, t4),
        bucket(b5_lo, b5_hi, t5),
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    reason_sk: int = 1,
    b1_lo: int = 1, b1_hi: int = 20, t1: int = 74129,
    b2_lo: int = 21, b2_hi: int = 40, t2: int = 122840,
    b3_lo: int = 41, b3_hi: int = 60, t3: int = 56580,
    b4_lo: int = 61, b4_hi: int = 80, t4: int = 10097,
    b5_lo: int = 81, b5_hi: int = 100, t5: int = 165306,
) -> cudf.DataFrame:
    """
    SQL: SELECT CASE WHEN (count(*) WHERE ss_quantity BETWEEN 1 AND 20) > 74129
                THEN avg(ss_ext_discount_amt) ELSE avg(ss_net_paid) END bucket1, ...
         FROM reason WHERE r_reason_sk = 1;
    Description: Computes 5 conditional aggregate "buckets" over store_sales partitioned by ss_quantity ranges.
                 For each bucket returns avg(ss_ext_discount_amt) if count exceeds threshold, else avg(ss_net_paid).
    Params:
        reason_sk (int): Reason filter (must match an existing reason row for output to exist).
        bN_lo, bN_hi (int): Quantity range bounds for bucket N.
        tN (int): Count threshold for bucket N.
    """
    df_reason = tables["reason"]
    df_store_sales = tables["store_sales"]

    reason_filtered = df_reason[df_reason["r_reason_sk"] == reason_sk]
    if len(reason_filtered) == 0:
        return cudf.DataFrame({
            "bucket1": cudf.Series([], dtype="float64"),
            "bucket2": cudf.Series([], dtype="float64"),
            "bucket3": cudf.Series([], dtype="float64"),
            "bucket4": cudf.Series([], dtype="float64"),
            "bucket5": cudf.Series([], dtype="float64"),
        })

    q_series = df_store_sales["ss_quantity"]
    disc_series = df_store_sales["ss_ext_discount_amt"]
    net_series = df_store_sales["ss_net_paid"]

    # Build validity masks (True = not null), then fill nulls with sentinel before tensor conversion
    q_valid = torch.as_tensor((~q_series.isnull()).to_cupy())
    disc_valid = torch.as_tensor((~disc_series.isnull()).to_cupy())
    net_valid = torch.as_tensor((~net_series.isnull()).to_cupy())

    q_filled = q_series.fillna(0).astype("int64")
    disc_filled = disc_series.fillna(0).astype("float64")
    net_filled = net_series.fillna(0).astype("float64")

    ss_quantity_t = torch.as_tensor(q_filled.to_cupy(), dtype=torch.int64)
    ss_disc_t = torch.as_tensor(disc_filled.to_cupy(), dtype=torch.float64)
    ss_net_t = torch.as_tensor(net_filled.to_cupy(), dtype=torch.float64)

    b1, b2, b3, b4, b5 = _query_core(
        ss_quantity_t, q_valid,
        ss_disc_t, disc_valid,
        ss_net_t, net_valid,
        b1_lo, b1_hi, t1,
        b2_lo, b2_hi, t2,
        b3_lo, b3_hi, t3,
        b4_lo, b4_hi, t4,
        b5_lo, b5_hi, t5,
    )

    return cudf.DataFrame({
        "bucket1": [float(b1.item())],
        "bucket2": [float(b2.item())],
        "bucket3": [float(b3.item())],
        "bucket4": [float(b4.item())],
        "bucket5": [float(b5.item())],
    })
