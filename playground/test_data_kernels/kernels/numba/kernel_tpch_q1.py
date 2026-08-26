"""TPC-H Q1 -- Pricing Summary Report, fused Numba CUDA kernel."""

from itertools import product

import cudf
import pandas as pd
import torch
from numba import cuda

_TPB = 256
_BLOCKS_PER_SM = 32


def _num_blocks(n, device):
    max_blocks = torch.cuda.get_device_properties(device).multi_processor_count * _BLOCKS_PER_SM
    return max(1, min((n + _TPB - 1) // _TPB, max_blocks))

_NS_PER_UNIT = {
    "datetime64[ns]": 1,
    "datetime64[us]": 1_000,
    "datetime64[ms]": 1_000_000,
    "datetime64[s]": 1_000_000_000,
}
_RF_KEYS = ["A", "N", "R"]
_LS_KEYS = ["F", "O"]
_NUM_GROUPS = len(_RF_KEYS) * len(_LS_KEYS)


def _date_to_raw(date_str, dtype_str):
    """Convert date string to raw int matching a column's datetime resolution."""
    return pd.Timestamp(date_str).value // _NS_PER_UNIT.get(dtype_str, 1)


def _encode_groups(df):
    """Encode (l_returnflag, l_linestatus) -> int32 group id (0..5)."""
    rf, ls = df["l_returnflag"], df["l_linestatus"]
    rf_id = (torch.as_tensor((rf == "N").astype("int32"))
             + torch.as_tensor((rf == "R").astype("int32")) * 2)
    ls_id = torch.as_tensor((ls == "O").astype("int32"))
    return (rf_id * 2 + ls_id).to(torch.int32)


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


@cuda.jit
def _tpch_q1_kernel(qty, price, disc, tax, shipdate, gid, cutoff_raw,
                    s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count, n):
    idx = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(idx, n, stride):
        if shipdate[i] <= cutoff_raw:
            g = gid[i]
            p = price[i]
            d = disc[i]
            disc_price = p * (1.0 - d)
            cuda.atomic.add(s_qty, g, qty[i])
            cuda.atomic.add(s_bprice, g, p)
            cuda.atomic.add(s_dprice, g, disc_price)
            cuda.atomic.add(s_charge, g, disc_price * (1.0 + tax[i]))
            cuda.atomic.add(s_disc, g, d)
            cuda.atomic.add(s_count, g, 1.0)


def tpch_q1(df, cutoff_date="1998-09-02"):
    """Run TPC-H Q1 via fused Numba CUDA kernel. Returns cuDF DataFrame."""
    qty, price, disc, tax, shipdate, gid, cutoff_raw = _q1_prepare(df, cutoff_date)
    n = len(df)
    dev = qty.device
    s_qty = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_bprice = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_dprice = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_charge = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_disc = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)
    s_count = torch.zeros(_NUM_GROUPS, device=dev, dtype=torch.float64)

    if n == 0:
        return _build_result(s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count)

    blocks = _num_blocks(n, dev)
    _tpch_q1_kernel[blocks, _TPB](
        cuda.as_cuda_array(qty),
        cuda.as_cuda_array(price),
        cuda.as_cuda_array(disc),
        cuda.as_cuda_array(tax),
        cuda.as_cuda_array(shipdate),
        cuda.as_cuda_array(gid),
        cutoff_raw,
        cuda.as_cuda_array(s_qty),
        cuda.as_cuda_array(s_bprice),
        cuda.as_cuda_array(s_dprice),
        cuda.as_cuda_array(s_charge),
        cuda.as_cuda_array(s_disc),
        cuda.as_cuda_array(s_count),
        n,
    )
    return _build_result(s_qty, s_bprice, s_dprice, s_charge, s_disc, s_count).sort_values(
        ["l_returnflag", "l_linestatus"]).reset_index(drop=True)
