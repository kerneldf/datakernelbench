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
    price_ptr,
    discount_ptr,
    shipdate_ptr,
    promo_ptr,
    out_ptr,
    date_lo,
    date_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load shipdate first to filter early
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=0)
    
    # Date filter
    date_ok = (shipdate >= date_lo) & (shipdate < date_hi)
    
    # Load price and discount only if date ok (conditional load saves bandwidth)
    price = tl.load(price_ptr + offs, mask=mask & date_ok, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask & date_ok, other=0.0)
    
    revenue = price * (1.0 - discount)
    
    # Load promo flag (int32)
    promo = tl.load(promo_ptr + offs, mask=mask, other=0)
    
    # Accumulate
    total_rev = tl.sum(tl.where(date_ok, revenue, 0.0))
    promo_rev = tl.sum(tl.where(date_ok & (promo == 1), revenue, 0.0))
    
    # Atomic add to output [total, promo]
    tl.atomic_add(out_ptr, total_rev, sem="relaxed")
    tl.atomic_add(out_ptr + 1, promo_rev, sem="relaxed")
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q14_triton_")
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
) -> float:
    n = l_extendedprice.numel()
    # Output tensor: [total_revenue, promo_revenue]
    out = torch.zeros(2, dtype=torch.float64, device=l_extendedprice.device)
    
    # Ensure promo is int32 for kernel
    promo_int = p_type_is_promo.to(torch.int32)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._promo_revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        promo_int,
        out,
        shipdate_lo_days,
        shipdate_hi_days,
        n,
    )
    
    total = out[0].item()
    promo = out[1].item()
    
    if total == 0.0:
        return 0.0
    return 100.0 * promo / total

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL: SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue FROM lineitem, part WHERE l_partkey = p_partkey AND l_shipdate >= date '1995-09-01' AND l_shipdate < CAST('1995-10-01' AS date);
    Description: Computes the percentage of revenue from promotional parts shipped in a given month. Uses cuDF for join/string filtering and a fused Triton kernel for scan/aggregation to minimize HBM traffic.
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables.
        shipdate_lo (str): Inclusive lower bound on l_shipdate.
        shipdate_hi (str): Exclusive upper bound on l_shipdate.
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
    return float(res)
