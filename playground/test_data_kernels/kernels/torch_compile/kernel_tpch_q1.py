"""TPC-H Q1 via torch.compile — Pricing Summary Report."""

from itertools import product

import torch
import pandas as pd
import cudf


def _lazy_compile(fn):
    """Compile on first call (like Triton), so import never fails."""
    compiled = [None]

    def wrapper(*args, **kwargs):
        if compiled[0] is None:
            compiled[0] = torch.compile(fn)
        return compiled[0](*args, **kwargs)
    return wrapper


_NS_PER_UNIT = {
    "datetime64[ns]": 1,
    "datetime64[us]": 1_000,
    "datetime64[ms]": 1_000_000,
    "datetime64[s]": 1_000_000_000,
}
_RF_KEYS = ["A", "N", "R"]
_LS_KEYS = ["F", "O"]
_NUM_GROUPS = len(_RF_KEYS) * len(_LS_KEYS)  # 6


def _date_to_raw(date_str, dtype_str):
    """Convert date string to raw int matching a column's datetime resolution."""
    return pd.Timestamp(date_str).value // _NS_PER_UNIT.get(dtype_str, 1)


def _encode_groups(df):
    """Encode (l_returnflag, l_linestatus) -> int32 group id (0..5)."""
    rf, ls = df["l_returnflag"], df["l_linestatus"]
    rf_id = (torch.as_tensor((rf == "N").astype("int32"))
             + torch.as_tensor((rf == "R").astype("int32")) * 2)
    ls_id = torch.as_tensor((ls == "O").astype("int32"))
    return rf_id * 2 + ls_id


def _build_result(s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count):
    """Convert per-group accumulators into a cuDF DataFrame."""
    vals = torch.stack([s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count]).cpu().numpy()
    rows = []
    for g, (rf, ls) in enumerate(product(_RF_KEYS, _LS_KEYS)):
        cnt = float(vals[5, g])
        if cnt > 0:
            rows.append({
                "l_returnflag": rf, "l_linestatus": ls,
                "sum_qty": float(vals[0, g]), "sum_base_price": float(vals[1, g]),
                "sum_disc_price": float(vals[2, g]), "sum_charge": float(vals[3, g]),
                "avg_qty": float(vals[0, g]) / cnt, "avg_price": float(vals[1, g]) / cnt,
                "avg_disc": float(vals[4, g]) / cnt, "count_order": int(cnt),
            })
    return cudf.DataFrame(rows)


def _q1_prepare(df, cutoff_date):
    """Extract tensors, group ids, and date cutoff from a lineitem DataFrame."""
    dtype_str = str(df["l_shipdate"].dtype)
    cutoff_raw = _date_to_raw(cutoff_date, dtype_str)
    qty = torch.as_tensor(df["l_quantity"]).double()
    price = torch.as_tensor(df["l_extendedprice"]).double()
    disc = torch.as_tensor(df["l_discount"]).double()
    tax = torch.as_tensor(df["l_tax"]).double()
    shipdate = torch.as_tensor(df["l_shipdate"].astype("int64"))
    gid = _encode_groups(df)
    return qty, price, disc, tax, shipdate, gid, cutoff_raw


def _tpch_q1_impl(qty, price, disc, tax, shipdate, gid,
                  cutoff_raw, num_groups):
    keep = shipdate <= cutoff_raw
    qty_f, price_f = qty[keep], price[keep]
    disc_f, tax_f = disc[keep], tax[keep]
    gid_f = gid[keep].long()

    disc_price_f = price_f * (1.0 - disc_f)
    charge_f = disc_price_f * (1.0 + tax_f)

    def zeros():
        return torch.zeros(num_groups, dtype=torch.float64, device=qty.device)
    s_qty, s_bprice, s_dprice = zeros(), zeros(), zeros()
    s_charge, s_disc, s_count = zeros(), zeros(), zeros()

    s_qty.scatter_add_(0, gid_f, qty_f)
    s_bprice.scatter_add_(0, gid_f, price_f)
    s_dprice.scatter_add_(0, gid_f, disc_price_f)
    s_charge.scatter_add_(0, gid_f, charge_f)
    s_disc.scatter_add_(0, gid_f, disc_f)
    s_count.scatter_add_(0, gid_f, torch.ones_like(qty_f))

    return s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count


@_lazy_compile
def _tpch_q1_compiled(qty, price, disc, tax, shipdate, gid,
                      cutoff_raw, num_groups):
    return _tpch_q1_impl(
        qty, price, disc, tax, shipdate, gid, cutoff_raw, num_groups,
    )


def tpch_q1(df, cutoff_date="1998-09-02"):
    """Run TPC-H Q1 via torch.compile. Returns cuDF DataFrame."""
    qty, price, disc, tax, shipdate, gid, cutoff_raw = _q1_prepare(df, cutoff_date)
    results = _tpch_q1_compiled(
        qty, price, disc, tax, shipdate, gid, cutoff_raw, _NUM_GROUPS,
    )
    return _build_result(*results).sort_values(
        ["l_returnflag", "l_linestatus"]).reset_index(drop=True)


def tpch_q1_eager(df, cutoff_date="1998-09-02"):
    """Run TPC-H Q1 in eager mode. Returns cuDF DataFrame."""
    qty, price, disc, tax, shipdate, gid, cutoff_raw = _q1_prepare(df, cutoff_date)
    results = _tpch_q1_impl(
        qty, price, disc, tax, shipdate, gid, cutoff_raw, _NUM_GROUPS,
    )
    return _build_result(*results).sort_values(
        ["l_returnflag", "l_linestatus"]).reset_index(drop=True)
