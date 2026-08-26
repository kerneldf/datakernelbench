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
    reset_to_zero=["total_ptr", "promo_ptr"],
)
@triton.jit
def _promo_revenue_kernel(
    extendedprice_ptr, discount_ptr, promo_ptr, shipdate_ptr,
    date_lo, date_hi, total_ptr, promo_ptr_out, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    extendedprice = tl.load(extendedprice_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    promo = tl.load(promo_ptr + offs, mask=mask, other=0.0)

    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)
    revenue = tl.where(keep, extendedprice * (1.0 - discount), 0.0)
    promo_mask = keep & (promo > 0.5)
    promo_rev = tl.where(promo_mask, extendedprice * (1.0 - discount), 0.0)

    block_total = tl.sum(revenue, axis=0)
    block_promo = tl.sum(promo_rev, axis=0)

    tl.atomic_add(total_ptr, block_total)
    tl.atomic_add(promo_ptr_out, block_promo)
'''

def _load_kernels():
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
    p_type_is_promo: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    n = l_extendedprice.numel()
    total = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    promo_sum = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._promo_revenue_kernel[grid](
        l_extendedprice, l_discount, p_type_is_promo.float(), l_shipdate_days,
        shipdate_lo_days, shipdate_hi_days, total, promo_sum, n,
    )
    return 100.0 * promo_sum / total

def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    if p_type_is_promo.dtype != torch.bool:
        p_type_is_promo = p_type_is_promo.bool()
    return _launch_promo_revenue(l_extendedprice, l_discount, p_type_is_promo, l_shipdate_days, shipdate_lo_days, shipdate_hi_days)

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
    p_type_is_promo_t = torch.as_tensor(joined["p_type_is_promo"].to_cupy(), dtype=torch.bool)

    res = _query_core(
        l_extendedprice_t,
        l_discount_t,
        l_shipdate_days_t,
        p_type_is_promo_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )
    return float(res.item())
