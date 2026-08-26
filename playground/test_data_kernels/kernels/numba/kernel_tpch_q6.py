"""TPC-H Q6 -- Revenue from discounted shipments, fused Numba CUDA kernel."""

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


@cuda.jit(fastmath=True)
def _tpch_q6_kernel(price, discount, quantity, shipdate,
                    date_lo, date_hi, disc_lo, disc_hi, qty_hi, out, n):
    idx = cuda.grid(1)
    stride = cuda.gridsize(1)
    local_sum = 0.0
    for i in range(idx, n, stride):
        sd = shipdate[i]
        d = discount[i]
        q = quantity[i]
        if (sd >= date_lo and sd < date_hi
                and d >= disc_lo and d <= disc_hi
                and q < qty_hi):
            local_sum += price[i] * d
    cuda.atomic.add(out, 0, local_sum)


def tpch_q6(df, start_date="1994-01-01", end_date="1995-01-01",
            disc_lo=0.05, disc_hi=0.07, qty_hi=24.0):
    """Run TPC-H Q6 via fused Numba CUDA kernel. Returns revenue as float."""
    price, discount, quantity, shipdate, date_lo, date_hi = _q6_prepare(
        df, start_date, end_date,
    )
    n = len(df)
    out = torch.zeros(1, dtype=torch.float64, device=price.device)
    if n == 0:
        return 0.0

    blocks = _num_blocks(n, price.device)
    _tpch_q6_kernel[blocks, _TPB](
        cuda.as_cuda_array(price),
        cuda.as_cuda_array(discount),
        cuda.as_cuda_array(quantity),
        cuda.as_cuda_array(shipdate),
        date_lo,
        date_hi,
        disc_lo,
        disc_hi,
        qty_hi,
        cuda.as_cuda_array(out),
        n,
    )
    return out.item()
