"""TPC-H Q6 via torch.compile — revenue from discounted shipments."""

import torch
import pandas as pd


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


def _date_to_raw(date_str, dtype_str):
    """Convert date string to raw int matching a column's datetime resolution."""
    return pd.Timestamp(date_str).value // _NS_PER_UNIT.get(dtype_str, 1)


def _q6_prepare(df, start_date, end_date):
    """Extract tensors and date bounds from a lineitem DataFrame."""
    dtype_str = str(df["l_shipdate"].dtype)
    price = torch.as_tensor(df["l_extendedprice"]).double()
    discount = torch.as_tensor(df["l_discount"]).double()
    quantity = torch.as_tensor(df["l_quantity"]).double()
    shipdate = torch.as_tensor(df["l_shipdate"].astype("int64"))
    date_lo = _date_to_raw(start_date, dtype_str)
    date_hi = _date_to_raw(end_date, dtype_str)
    return price, discount, quantity, shipdate, date_lo, date_hi


def _tpch_q6_impl(price, discount, quantity, shipdate,
                  date_lo, date_hi, disc_lo, disc_hi, qty_hi):
    mask = (
        (shipdate >= date_lo) & (shipdate < date_hi)
        & (discount >= disc_lo) & (discount <= disc_hi)
        & (quantity < qty_hi)
    )
    return (price[mask] * discount[mask]).sum()


@_lazy_compile
def _tpch_q6_compiled(price, discount, quantity, shipdate,
                      date_lo, date_hi, disc_lo, disc_hi, qty_hi):
    return _tpch_q6_impl(
        price, discount, quantity, shipdate, date_lo, date_hi, disc_lo, disc_hi, qty_hi,
    )


def tpch_q6(df, start_date="1994-01-01", end_date="1995-01-01",
                          disc_lo=0.05, disc_hi=0.07, qty_hi=24.0):
    """Run TPC-H Q6 via torch.compile. Returns revenue as float."""
    price, discount, quantity, shipdate, date_lo, date_hi = _q6_prepare(
        df, start_date, end_date,
    )
    return _tpch_q6_compiled(
        price, discount, quantity, shipdate,
        date_lo, date_hi, disc_lo, disc_hi, qty_hi,
    ).item()


def tpch_q6_eager(df, start_date="1994-01-01", end_date="1995-01-01",
                  disc_lo=0.05, disc_hi=0.07, qty_hi=24.0):
    """Run TPC-H Q6 in eager mode. Returns revenue as float."""
    price, discount, quantity, shipdate, date_lo, date_hi = _q6_prepare(
        df, start_date, end_date,
    )
    return _tpch_q6_impl(
        price, discount, quantity, shipdate,
        date_lo, date_hi, disc_lo, disc_hi, qty_hi,
    ).item()
