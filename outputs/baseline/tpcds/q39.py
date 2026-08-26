import torch
import cudf
import typing


def _query_core(
    w_warehouse_sk: torch.Tensor,
    i_item_sk: torch.Tensor,
    d_moy: torch.Tensor,
    stdev: torch.Tensor,
    mean_qty: torch.Tensor,
    cov_threshold: float,
    moy1: int,
    moy2: int,
) -> tuple[torch.Tensor, ...]:
    # Compute cov = stdev / mean (NaN when mean == 0)
    zero = torch.zeros_like(mean_qty)
    safe_mean = torch.where(mean_qty == 0, torch.ones_like(mean_qty), mean_qty)
    cov = torch.where(
        mean_qty == 0,
        torch.full_like(mean_qty, float("nan")),
        stdev / safe_mean,
    )
    # Filter expression: CASE mean WHEN 0 THEN 0 ELSE stdev/mean END > cov_threshold
    cov_for_filter = torch.where(mean_qty == 0, zero, stdev / safe_mean)
    keep = cov_for_filter > cov_threshold

    w_sk = w_warehouse_sk[keep]
    i_sk = i_item_sk[keep]
    moy = d_moy[keep]
    mean_v = mean_qty[keep]
    cov_v = cov[keep]

    # Split into inv1 (d_moy == moy1) and inv2 (d_moy == moy2)
    m1 = moy == moy1
    m2 = moy == moy2

    w1 = w_sk[m1]
    i1 = i_sk[m1]
    d1 = moy[m1]
    mean1 = mean_v[m1]
    cov1 = cov_v[m1]

    w2 = w_sk[m2]
    i2 = i_sk[m2]
    d2 = moy[m2]
    mean2 = mean_v[m2]
    cov2 = cov_v[m2]

    # Self-join on (i_item_sk, w_warehouse_sk).
    # Build composite key. Use int64 combine.
    # Assume w_warehouse_sk fits in 32 bits; combine: key = (i_item_sk << 32) | w_warehouse_sk
    i1_64 = i1.to(torch.int64)
    w1_64 = w1.to(torch.int64)
    i2_64 = i2.to(torch.int64)
    w2_64 = w2.to(torch.int64)

    key1 = (i1_64 << 32) | (w1_64 & 0xFFFFFFFF)
    key2 = (i2_64 << 32) | (w2_64 & 0xFFFFFFFF)

    # Cross-match via broadcasting (small cardinality expected)
    # Build pairwise equality matrix
    eq = key1.unsqueeze(1) == key2.unsqueeze(0)  # [n1, n2]
    idx1, idx2 = torch.nonzero(eq, as_tuple=True)

    out_w1 = w1[idx1]
    out_i1 = i1[idx1]
    out_d1 = d1[idx1]
    out_mean1 = mean1[idx1]
    out_cov1 = cov1[idx1]

    out_w2 = w2[idx2]
    out_i2 = i2[idx2]
    out_d2 = d2[idx2]
    out_mean2 = mean2[idx2]
    out_cov2 = cov2[idx2]

    # Order by inv1.w_warehouse_sk, inv1.i_item_sk, inv1.d_moy, inv1.mean, inv1.cov,
    #          inv2.d_moy, inv2.mean, inv2.cov  (NaN treated as smallest -> NULLS FIRST ASC)
    n = out_w1.shape[0]
    if n > 0:
        # Replace NaN with -inf for sort to mimic NULLS FIRST ASC
        def nan_to_min(t: torch.Tensor) -> torch.Tensor:
            if t.dtype.is_floating_point:
                return torch.where(torch.isnan(t), torch.full_like(t, float("-inf")), t)
            return t

        keys = [
            nan_to_min(out_cov2.to(torch.float64)),
            nan_to_min(out_mean2.to(torch.float64)),
            out_d2.to(torch.int64),
            nan_to_min(out_cov1.to(torch.float64)),
            nan_to_min(out_mean1.to(torch.float64)),
            out_d1.to(torch.int64),
            out_i1.to(torch.int64),
            out_w1.to(torch.int64),
        ]
        # Stable sort from least significant to most significant
        order = torch.arange(n, device=out_w1.device)
        for k in keys:
            sub = torch.argsort(k[order], stable=True)
            order = order[sub]

        out_w1 = out_w1[order]
        out_i1 = out_i1[order]
        out_d1 = out_d1[order]
        out_mean1 = out_mean1[order]
        out_cov1 = out_cov1[order]
        out_w2 = out_w2[order]
        out_i2 = out_i2[order]
        out_d2 = out_d2[order]
        out_mean2 = out_mean2[order]
        out_cov2 = out_cov2[order]

    return (
        out_w1, out_i1, out_d1, out_mean1, out_cov1,
        out_w2, out_i2, out_d2, out_mean2, out_cov2,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    d_year_val: int = 2001,
    cov_threshold: float = 1.0,
    moy1: int = 1,
    moy2: int = 2,
) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q39-style self-join on inventory coefficient-of-variation between two months.
    Description:
        Aggregates inventory quantity per (warehouse, item, month) for a given year,
        computes stddev/mean (cov), filters cov > threshold, then self-joins
        d_moy=moy1 with d_moy=moy2 on (i_item_sk, w_warehouse_sk) and orders results.
    Params:
        d_year_val (int): year filter for date_dim.
        cov_threshold (float): coefficient-of-variation lower bound.
        moy1 (int): first month for inv1.
        moy2 (int): second month for inv2.
    """
    df_inventory = tables["inventory"]
    df_item = tables["item"]
    df_warehouse = tables["warehouse"]
    df_date_dim = tables["date_dim"]

    # Filter date_dim by year
    dd = df_date_dim[df_date_dim["d_year"] == d_year_val][["d_date_sk", "d_moy"]]

    # Join inventory with date_dim
    inv = df_inventory[
        ["inv_item_sk", "inv_warehouse_sk", "inv_date_sk", "inv_quantity_on_hand"]
    ].merge(dd, left_on="inv_date_sk", right_on="d_date_sk")

    # Join with warehouse
    inv = inv.merge(
        df_warehouse[["w_warehouse_sk"]],
        left_on="inv_warehouse_sk",
        right_on="w_warehouse_sk",
    )

    # Join with item
    inv = inv.merge(
        df_item[["i_item_sk"]],
        left_on="inv_item_sk",
        right_on="i_item_sk",
    )

    # Group by (w_warehouse_sk, i_item_sk, d_moy) and compute stddev_samp + avg
    grouped = inv.groupby(
        ["w_warehouse_sk", "i_item_sk", "d_moy"], as_index=False
    ).agg({"inv_quantity_on_hand": ["std", "mean"]})
    # Flatten columns
    grouped.columns = ["w_warehouse_sk", "i_item_sk", "d_moy", "stdev", "mean_qty"]

    # Keep only rows for moy1 or moy2 (filter applied in core too, but reduces work)
    grouped = grouped[(grouped["d_moy"] == moy1) | (grouped["d_moy"] == moy2)]

    # Fill NaN stdev (single-sample groups) — let core handle NaN naturally
    w_t = torch.as_tensor(grouped["w_warehouse_sk"].astype("int64").to_cupy(), dtype=torch.int64)
    i_t = torch.as_tensor(grouped["i_item_sk"].astype("int64").to_cupy(), dtype=torch.int64)
    m_t = torch.as_tensor(grouped["d_moy"].astype("int64").to_cupy(), dtype=torch.int64)
    stdev_t = torch.as_tensor(grouped["stdev"].astype("float64").to_cupy(), dtype=torch.float64)
    mean_t = torch.as_tensor(grouped["mean_qty"].astype("float64").to_cupy(), dtype=torch.float64)

    (
        out_w1, out_i1, out_d1, out_mean1, out_cov1,
        out_w2, out_i2, out_d2, out_mean2, out_cov2,
    ) = _query_core(w_t, i_t, m_t, stdev_t, mean_t, cov_threshold, moy1, moy2)

    return cudf.DataFrame({
        "wsk1": out_w1,
        "isk1": out_i1,
        "dmoy1": out_d1,
        "mean1": out_mean1,
        "cov1": out_cov1,
        "w_warehouse_sk": out_w2,
        "i_item_sk": out_i2,
        "d_moy": out_d2,
        "mean": out_mean2,
        "cov": out_cov2,
    })
