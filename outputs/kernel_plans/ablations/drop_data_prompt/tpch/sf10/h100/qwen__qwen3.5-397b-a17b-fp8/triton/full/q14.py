import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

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
def _promo_revenue_kernel(
    shipdate_ptr,
    extendedprice_ptr,
    discount_ptr,
    is_promo_ptr,
    date_lo,
    date_hi,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for promo revenue calculation.
    
    Memory-bound optimization:
    - Single pass: filter + project + aggregate
    - Conditional loads: fp64 columns loaded only for date-passing rows
    - Two accumulators: total revenue and promo revenue
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load shipdate first (cheap int32 check) - use date_hi as safe other
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    
    # Date filter in registers
    date_keep = (shipdate >= date_lo) & (shipdate < date_hi)
    keep = mask & date_keep
    
    # Conditional load of expensive fp64 columns only for rows passing date filter
    extendedprice = tl.load(extendedprice_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    is_promo = tl.load(is_promo_ptr + offs, mask=keep, other=0)
    
    # Project revenue in registers
    revenue = extendedprice * (1.0 - discount)
    
    # Accumulate: total and promo revenue
    total_rev = tl.sum(tl.where(keep, revenue, 0.0))
    promo_rev = tl.sum(tl.where(keep & (is_promo != 0), revenue, 0.0))
    
    # Atomic add to output [total, promo]
    tl.atomic_add(out_ptr, total_rev, sem="relaxed")
    tl.atomic_add(out_ptr + 1, promo_rev, sem="relaxed")
'''

def _load_kernels():
    """
    Load Triton kernels from temporary on-disk file.
    Required because @triton.jit needs real file paths for compilation.
    """
    tmpdir = tempfile.mkdtemp(prefix="promo_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Fused Triton kernel for promo revenue calculation.
    
    GPU (Triton): Single kernel launch for filter + project + aggregate
    - Loads shipdate first (cheap int32) to filter early
    - Conditional load of fp64 columns only for date-passing rows (reduces HBM traffic)
    - Computes total and promo revenue in one pass with tl.atomic_add
    - Autotuned BLOCK_SIZE/num_warps/num_stages for H100
    
    Why faster than reference:
    - Reference: 4 separate torch operations (mask, multiply, where, sum x2)
    - This: 1 fused kernel, fewer HBM passes, conditional loads for selectivity
    
    Args:
        l_extendedprice: float64 tensor of lineitem extended prices
        l_discount: float64 tensor of lineitem discounts
        l_shipdate_days: int32 tensor of ship dates as epoch days
        p_type_is_promo: bool/int tensor indicating promo parts
        shipdate_lo_days: int32 lower bound (inclusive)
        shipdate_hi_days: int32 upper bound (exclusive)
    
    Returns:
        torch.Tensor: scalar float64 promo revenue percentage
    """
    n = l_extendedprice.numel()
    out = torch.zeros(2, dtype=torch.float64, device=l_extendedprice.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._promo_revenue_kernel[grid](
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
        out,
        n,
    )
    
    total = out[0]
    promo = out[1]
    # Avoid division by zero
    result = torch.where(total > 0, 100.0 * promo / total, torch.zeros_like(total))
    return result

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL: SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue FROM lineitem, part WHERE l_partkey = p_partkey AND l_shipdate >= date '1995-09-01' AND l_shipdate < CAST('1995-10-01' AS date);
    
    Description: Computes the percentage of revenue from promotional parts shipped in a given month.
    - cuDF: Join lineitem and part tables, extract promo flag from p_type string comparison
    - GPU (Triton): Fused kernel for date filter + revenue projection + aggregation in single pass
    - Optimization: Conditional loads reduce HBM traffic - fp64 columns loaded only for rows passing date filter
    - Memory-bound tactic: Fusion reduces multiple passes over HBM; autotuned for H100 bandwidth
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables ("lineitem", "part")
        shipdate_lo (str): Inclusive lower bound on l_shipdate (YYYY-MM-DD format)
        shipdate_hi (str): Exclusive upper bound on l_shipdate (YYYY-MM-DD format)
    
    Returns:
        float: Promo revenue percentage (0-100 range)
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Convert date bounds to int32 epoch days (matches column encoding)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Precompute promo flag on part side before join (string op stays in cuDF)
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    # Join lineitem with part promo flag
    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    # Transfer to GPU tensors with correct dtypes
    # shipdate: int32 epoch days for efficient comparison
    l_shipdate_days_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    # Revenue columns: float64 for precision in aggregates
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    # Promo flag: bool for kernel predicate
    p_type_is_promo_t = torch.as_tensor(joined["p_type_is_promo"].astype("bool").to_cupy())

    # Execute fused Triton kernel
    res = _query_core(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return float(res.item())
