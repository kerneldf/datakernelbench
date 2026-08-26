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
    reset_to_zero=["total_ptr", "promo_sum_ptr"],
)
@triton.jit
def _promo_revenue_kernel(
    l_extendedprice_ptr,
    l_discount_ptr,
    l_shipdate_ptr,
    p_type_is_promo_ptr,
    date_lo,
    date_hi,
    total_ptr,
    promo_sum_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: filter by shipdate, compute revenue, and accumulate
    total revenue and promo revenue in parallel.
    
    Strategy:
    1. Load shipdate with mask to avoid OOB reads (low selectivity)
    2. Compute date predicate in registers
    3. Load expensive columns (price, discount, promo flag) conditionally
    4. Project revenue in registers
    5. Atomic add to global accumulators
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Step 1: Load shipdate with safe other value (out-of-range date)
    # This ensures OOB lanes fail the date predicate
    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=date_hi)
    
    # Step 2: Date filter in registers
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)
    
    # Step 3: Load expensive columns only for rows that pass date filter
    discount = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    extendedprice = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    p_type_is_promo = tl.load(p_type_is_promo_ptr + offs, mask=keep, other=0)
    
    # Step 4: Compute revenue in registers
    revenue = extendedprice * (1.0 - discount)
    
    # Step 5: Accumulate totals
    # Total revenue: sum over all matching rows
    total_rev = tl.where(keep, revenue, 0.0)
    tl.atomic_add(total_ptr, tl.sum(total_rev))
    
    # Promo revenue: sum only for promo items
    promo_rev = tl.where(keep & p_type_is_promo, revenue, 0.0)
    tl.atomic_add(promo_sum_ptr, tl.sum(promo_rev))
'''

def _load_kernels():
    """Load Triton kernel from string into temporary module."""
    tmpdir = tempfile.mkdtemp(prefix="q14_triton_")
    path = os.path.join(tmpdir, "_q14_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q14_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL: SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue FROM lineitem, part WHERE l_partkey = p_partkey AND l_shipdate >= date '1995-09-01' AND l_shipdate < CAST('1995-10-01' AS date);
    
    Description: Computes the percentage of revenue from promotional parts shipped in a given month.
    Uses a fused Triton kernel to:
    1. Filter lineitem rows by shipdate (date predicate in registers, conditional loads)
    2. Compute revenue = extendedprice * (1 - discount) for matching rows
    3. Atomically accumulate total revenue and promo revenue in parallel
    4. Return 100 * promo_revenue / total_revenue
    
    This fused approach reduces HBM traffic vs. multi-pass eager evaluation by:
    - Loading shipdate once, using it to gate expensive columns (price, discount, promo flag)
    - Computing revenue in registers (one pass over data)
    - Atomic adds to two output scalars (minimal overhead)
    
    Params:
        shipdate_lo (str): inclusive lower bound on l_shipdate (default "1995-09-01").
        shipdate_hi (str): exclusive upper bound on l_shipdate (default "1995-10-01").
    
    Returns:
        float: percentage of revenue from PROMO items (100 * sum(promo_rev) / sum(total_rev)).
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Convert date strings to int32 epoch days
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Precompute promo flag on part side (cuDF, small table ~2M rows)
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    # Join lineitem with part projection
    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    # Tensorize columns: all float64 for consistency with reference
    l_extendedprice = torch.as_tensor(
        joined["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount = torch.as_tensor(
        joined["l_discount"].to_cupy(), dtype=torch.float64
    )
    l_shipdate_days = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32
    )
    p_type_is_promo = torch.as_tensor(
        joined["p_type_is_promo"].astype("bool").to_cupy(), dtype=torch.bool
    )

    n = l_extendedprice.numel()

    # Output buffers: one for total revenue, one for promo revenue
    total_revenue = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    promo_sum = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)

    # Launch fused kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._promo_revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
        total_revenue,
        promo_sum,
        n,
    )

    # Compute result: 100 * promo_sum / total_revenue
    total_val = float(total_revenue.item())
    promo_val = float(promo_sum.item())
    
    if total_val == 0.0:
        result = 0.0
    else:
        result = 100.0 * promo_val / total_val

    return result
