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
    reset_to_zero=["total_out_ptr", "promo_out_ptr"],
)
@triton.jit
def _promo_revenue_kernel(
    l_extendedprice_ptr,
    l_discount_ptr,
    l_shipdate_ptr,
    p_type_is_promo_ptr,
    shipdate_lo,
    shipdate_hi,
    total_out_ptr,
    promo_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for promo revenue percentage.
    Filters by shipdate range, computes:
      - total_revenue = sum(l_extendedprice * (1 - l_discount)) over all filtered rows
      - promo_revenue = sum(l_extendedprice * (1 - l_discount)) for rows where p_type_is_promo
    Uses atomic_add to accumulate global sums.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load shipdate (used for filtering)
    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=shipdate_hi)
    
    # Date filter: keep only rows in [shipdate_lo, shipdate_hi)
    date_keep = mask & (shipdate >= shipdate_lo) & (shipdate < shipdate_hi)
    
    # Load price and discount (conditional on date_keep to save bandwidth)
    l_extendedprice = tl.load(l_extendedprice_ptr + offs, mask=date_keep, other=0.0)
    l_discount = tl.load(l_discount_ptr + offs, mask=date_keep, other=0.0)
    
    # Load promo flag (conditional on date_keep)
    p_type_is_promo = tl.load(p_type_is_promo_ptr + offs, mask=date_keep, other=0)
    
    # Compute revenue = l_extendedprice * (1 - l_discount)
    revenue = l_extendedprice * (1.0 - l_discount)
    
    # Compute promo_revenue: only where p_type_is_promo is True
    promo_revenue = tl.where(p_type_is_promo, revenue, 0.0)
    
    # Atomic add to global sums
    tl.atomic_add(total_out_ptr, tl.sum(tl.where(date_keep, revenue, 0.0)))
    tl.atomic_add(promo_out_ptr, tl.sum(promo_revenue))
'''

def _load_kernels():
    """Load Triton kernels from source string via tempfile."""
    tmpdir = tempfile.mkdtemp(prefix="promo_triton_")
    path = os.path.join(tmpdir, "_promo_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_promo_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _launch_promo_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Launch fused Triton kernel to compute promo revenue percentage.
    
    Args:
        l_extendedprice: extended price column (float64)
        l_discount: discount column (float64)
        l_shipdate_days: shipdate in int32 epoch days
        p_type_is_promo: boolean flag for promo type
        shipdate_lo_days: inclusive lower bound on shipdate (int32 epoch days)
        shipdate_hi_days: exclusive upper bound on shipdate (int32 epoch days)
    
    Returns:
        Scalar tensor: 100.0 * promo_sum / total_sum
    """
    n = l_extendedprice.numel()
    device = l_extendedprice.device
    
    # Output accumulators for global reduction
    total_out = torch.zeros(1, dtype=torch.float64, device=device)
    promo_out = torch.zeros(1, dtype=torch.float64, device=device)
    
    # Grid: one block per BLOCK_SIZE elements
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._promo_revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
        total_out,
        promo_out,
        n,
    )
    
    # Compute percentage: 100.0 * promo_sum / total_sum
    total_sum = total_out.squeeze(0)
    promo_sum = promo_out.squeeze(0)
    
    result = 100.0 * promo_sum / total_sum
    return result

def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Compute the promo revenue percentage using fused Triton kernel.
    
    This replaces the reference eager computation with a single GPU kernel pass
    that filters by shipdate, computes revenue, and accumulates both total and
    promo-filtered sums in parallel.
    
    Args:
        l_extendedprice: extended price (float64)
        l_discount: discount (float64)
        l_shipdate_days: shipdate in int32 epoch days
        p_type_is_promo: boolean promo flag
        shipdate_lo_days: inclusive lower bound (int32 epoch days)
        shipdate_hi_days: exclusive upper bound (int32 epoch days)
    
    Returns:
        Scalar tensor: promo revenue percentage (100.0 * promo_sum / total_sum)
    """
    return _launch_promo_revenue(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
    )

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL: SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue FROM lineitem, part WHERE l_partkey = p_partkey AND l_shipdate >= date '1995-09-01' AND l_shipdate < CAST('1995-10-01' AS date);
    Description: Computes the percentage of revenue from promotional parts shipped in a given month.
    Params:
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Precompute promo flag on part side before join
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    l_shipdate_days_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_type_is_promo_t = torch.as_tensor(joined["p_type_is_promo"].astype("bool").to_cupy())

    res = _query_core(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return float(res.item())
