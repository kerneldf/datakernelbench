import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q6_fused_kernel(
    price_ptr,
    discount_ptr,
    quantity_ptr,
    shipdate_ptr,
    date_lo,
    date_hi,
    thresh_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + project + aggregate kernel for TPC-H Q6.
    
    Loads thresholds from device memory (fp64) to preserve precision.
    Filters on shipdate (int32 days), discount (fp64), quantity (fp64).
    Projects price * discount for matching rows.
    Atomically accumulates sum into out_ptr.
    
    Memory-bound optimization: single pass over all four columns with early
    conditional loads on expensive price column to reduce HBM traffic.
    """
    # Load thresholds from device tensor
    disc_lo = tl.load(thresh_ptr)
    disc_hi = tl.load(thresh_ptr + 1)
    qty_hi = tl.load(thresh_ptr + 2)
    
    # Block-level loop: each thread handles one element
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load filter columns with OOB bounds that fail predicates
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=qty_hi)
    
    # Evaluate all predicates in registers (no extra HBM traffic)
    keep = (
        mask
        & (shipdate >= date_lo)
        & (shipdate < date_hi)
        & (discount >= disc_lo)
        & (discount <= disc_hi)
        & (quantity < qty_hi)
    )
    
    # Conditional load of expensive column (price) only when keep==True
    # Reduces HBM traffic for low-selectivity scans
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    
    # Project: price * discount, masked by keep
    revenue = tl.where(keep, price * discount, 0.0)
    
    # Block-local sum, then atomic add to global accumulator
    block_sum = tl.sum(revenue)
    tl.atomic_add(out_ptr, block_sum)
'''

def _load_kernels():
    """Load Triton kernels from _KERNEL_SOURCE string into temporary module."""
    tmpdir = tempfile.mkdtemp(prefix="q6_triton_")
    path = os.path.join(tmpdir, "_q6_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q6_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
    discount_lo: float = 0.05,
    discount_hi: float = 0.07,
    quantity_hi: float = 24.0,
) -> float:
    """
    SQL: SELECT sum(l_extendedprice * l_discount) AS revenue FROM lineitem
         WHERE l_shipdate >= CAST('1994-01-01' AS date)
           AND l_shipdate < CAST('1995-01-01' AS date)
           AND l_discount BETWEEN 0.05 AND 0.07
           AND l_quantity < 24;
    
    Description:
        Computes forecast revenue increase from eliminating discounts in a given range
        for a year. Uses a single fused Triton kernel to filter on all four predicates
        and accumulate sum(l_extendedprice * l_discount) in one GPU pass, avoiding
        intermediate HBM allocations and multiple kernel launches. Conditional loading
        of expensive columns reduces bandwidth for low-selectivity scans.
    
    Params:
        shipdate_lo (str): inclusive lower bound ship date (default '1994-01-01').
        shipdate_hi (str): exclusive upper bound ship date (default '1995-01-01').
        discount_lo (float): inclusive lower bound discount (default 0.05).
        discount_hi (float): inclusive upper bound discount (default 0.07).
        quantity_hi (float): exclusive upper bound quantity (default 24.0).
    
    Returns:
        float: sum(l_extendedprice * l_discount) for filtered rows.
    """
    df_lineitem = tables["lineitem"]
    
    # Convert date strings to int32 epoch days for efficient GPU comparison
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)
    
    # Transfer columns to GPU as fp64 tensors (preserve TPC-H precision)
    l_extendedprice = torch.as_tensor(
        df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount = torch.as_tensor(
        df_lineitem["l_discount"].to_cupy(), dtype=torch.float64
    )
    l_quantity = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    )
    
    # Convert shipdate to int32 epoch days on GPU
    l_shipdate_days = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    
    n = l_extendedprice.numel()
    
    # Allocate device accumulator (fp64 for precision)
    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    
    # Pack scalar thresholds in device fp64 tensor to preserve precision
    # (avoids Python float->kernel conversion issues)
    thresh = torch.tensor(
        [discount_lo, discount_hi, quantity_hi],
        dtype=torch.float64,
        device=l_extendedprice.device,
    )
    
    # Launch fused kernel with autotune over BLOCK_SIZE, num_warps, num_stages
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q6_fused_kernel[grid](
        l_extendedprice,
        l_discount,
        l_quantity,
        l_shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        thresh,
        out,
        n,
    )
    
    return float(out.item())
