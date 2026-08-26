"""
TPC-H Q1: filter(shipdate), group by (returnflag, linestatus), aggregates.
Self-contained: loads kernel_tpch_q1.cu via torch.utils.cpp_extension.load.
"""
from pathlib import Path
from itertools import product

import cudf
import pandas as pd
import torch
from torch.utils.cpp_extension import load

_dir = Path(__file__).resolve().parent
_build = _dir / ".build"
_build.mkdir(parents=True, exist_ok=True)

_ext = load(
    name="cuda_tpch_q1",
    sources=[str(_dir / "kernel_tpch_q1.cu")],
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

_RF_KEYS = ["A", "N", "R"]
_LS_KEYS = ["F", "O"]


def _encode_groups(df):
    rf, ls = df["l_returnflag"], df["l_linestatus"]
    rf_id = (
        torch.as_tensor((rf == "N").astype("int32"))
        + torch.as_tensor((rf == "R").astype("int32")) * 2
    )
    ls_id = torch.as_tensor((ls == "O").astype("int32"))
    return (rf_id * 2 + ls_id).to(torch.int32)


def _build_result(s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count):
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


def _prepare(df, cutoff_date):
    dtype_str = str(df["l_shipdate"].dtype)
    cutoff_raw = _date_to_raw(cutoff_date, dtype_str)
    qty = torch.as_tensor(df["l_quantity"])
    price = torch.as_tensor(df["l_extendedprice"])
    disc = torch.as_tensor(df["l_discount"])
    tax = torch.as_tensor(df["l_tax"])
    shipdate = torch.as_tensor(df["l_shipdate"].astype("int64"))
    gid = _encode_groups(df)
    return qty, price, disc, tax, shipdate, gid, cutoff_raw


def tpch_q1(df, cutoff_date="1998-09-02"):
    """Run TPC-H Q1 via raw CUDA. Generic dtype (float32/float64) like Triton. Returns cuDF DataFrame."""
    qty, price, disc, tax, shipdate, gid, cutoff_raw = _prepare(df, cutoff_date)
    s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count = _ext.tpch_q1(
        qty, price, disc, tax, shipdate, gid, cutoff_raw
    )
    return _build_result(s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count).sort_values(
        ["l_returnflag", "l_linestatus"]
    ).reset_index(drop=True)
