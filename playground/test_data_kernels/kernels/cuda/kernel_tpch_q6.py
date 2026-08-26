"""
TPC-H Q6: SUM(l_extendedprice * l_discount) with date/discount/quantity filters.
Self-contained: loads kernel_tpch_q6.cu via torch.utils.cpp_extension.load.
"""
from pathlib import Path

import pandas as pd
import torch
from torch.utils.cpp_extension import load

_dir = Path(__file__).resolve().parent
_build = _dir / ".build"
_build.mkdir(parents=True, exist_ok=True)

_ext = load(
    name="cuda_tpch_q6",
    sources=[str(_dir / "kernel_tpch_q6.cu")],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_90"],
    with_cuda=True,
    build_directory=_build,
)

_NS_PER_UNIT = {
    "datetime64[ns]": 1,
    "datetime64[us]": 1_000,
    "datetime64[ms]": 1_000_000,
    "datetime64[s]": 1_000_000_000,
}


def _date_to_raw(date_str: str, dtype_str: str) -> int:
    return pd.Timestamp(date_str).value // _NS_PER_UNIT.get(dtype_str, 1)


def _prepare(df, start_date, end_date):
    dtype_str = str(df["l_shipdate"].dtype)
    price = torch.as_tensor(df["l_extendedprice"])
    discount = torch.as_tensor(df["l_discount"])
    quantity = torch.as_tensor(df["l_quantity"])
    shipdate = torch.as_tensor(df["l_shipdate"].astype("int64"))
    date_lo = _date_to_raw(start_date, dtype_str)
    date_hi = _date_to_raw(end_date, dtype_str)
    return price, discount, quantity, shipdate, date_lo, date_hi


def tpch_q6(df, start_date="1994-01-01", end_date="1995-01-01",
            disc_lo=0.05, disc_hi=0.07, qty_hi=24.0):
    """Run TPC-H Q6 via raw CUDA. Generic dtype (float32/float64) like Triton. Returns revenue as float."""
    price, discount, quantity, shipdate, date_lo, date_hi = _prepare(
        df, start_date, end_date
    )
    return _ext.tpch_q6(
        price, discount, quantity, shipdate,
        date_lo, date_hi, disc_lo, disc_hi, qty_hi,
    )
