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
    reset_to_zero=["out_total", "out_promo"],
)
@triton.jit
def _promo_revenue_kernel(
    extendedprice_ptr, discount_ptr, shipdate_ptr, promo_ptr,
    date_lo, date_hi, out_total, out_promo, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Map program IDs to offsets
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load filter columns
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    promo_flag = tl.load(promo_ptr + offs, mask=mask, other=0)

    # Apply date filter
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    # Conditional loads for expensive columns
    price = tl.load(extendedprice_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(discount_ptr + offs, mask=keep, other=0.0)

    # Compute revenue and masked promo revenue
    revenue = tl.where(keep, price * (1.0 - disc), 0.0)
    promo_rev = tl.where(keep & promo_flag, revenue, 0.0)

    # Block reductions
    block_total = tl.sum(revenue)
    block_promo = tl.sum(promo_rev)

    # Global atomics
    tl.atomic_add(out_total, block_total)
    tl.atomic_add(out_promo, block_promo)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="tpch_qXX_triton_")
    path = os.path.join(tmpdir, "_promo_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_promo_kernels", path)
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
    Description: Computes the percentage of revenue from promotional parts shipped in a given month. Uses Triton fusion of filter+project+aggregation to minimize HBM passes (1x filter+load vs 4x eager); low selectivity benefiting conditional loads. Memory-bound path optimizes for bandwidth on H100.
    Params:
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Join in cuDF for promo flag
    part_proj = df_part[["p_partkey", "p_type"]].rename(columns={"p_partkey": "l_partkey"})
    part_proj["p_type_is_promo"] = part_proj["p_type"].str.startswith("PROMO")
    merged = df_lineitem.merge(part_proj, on="l_partkey", how="inner")

    # Tensorize
    extendedprice_t = torch.as_tensor(merged["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(merged["l_discount"].to_cupy(), dtype=torch.float64)
    shipdate_days_t = torch.as_tensor(
        ((merged["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    promo_t = torch.as_tensor(merged["p_type_is_promo"].astype("bool").to_cupy())

    n = extendedprice_t.numel()
    out_total = torch.zeros(1, dtype=torch.float64, device=extendedprice_t.device)
    out_promo = torch.zeros(1, dtype=torch.float64, device=extendedprice_t.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._promo_revenue_kernel[grid](
        extendedprice_t, discount_t, shipdate_days_t, promo_t,
        shipdate_lo_days, shipdate_hi_days, out_total, out_promo, n,
    )

    total = out_total.squeeze(0)
    promo_sum = out_promo.squeeze(0)
    result = 100.0 * promo_sum / total
    return float(result.item())
