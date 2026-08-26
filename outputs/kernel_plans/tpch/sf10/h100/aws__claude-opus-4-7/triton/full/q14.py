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
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q14_kernel(
    price_ptr,
    discount_ptr,
    shipdate_ptr,
    promo_ptr,
    date_lo,
    date_hi,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    promo = tl.load(promo_ptr + offs, mask=keep, other=0)

    revenue = price * (1.0 - discount)
    revenue = tl.where(keep, revenue, 0.0)
    promo_rev = tl.where(promo != 0, revenue, 0.0)

    tl.atomic_add(out_ptr + 0, tl.sum(revenue))
    tl.atomic_add(out_ptr + 1, tl.sum(promo_rev))
'''


def _load_kernels():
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
    SQL:
        SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN
                                 l_extendedprice * (1 - l_discount) ELSE 0 END)
                       / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue
        FROM lineitem, part
        WHERE l_partkey = p_partkey
          AND l_shipdate >= date '1995-09-01'
          AND l_shipdate <  date '1995-10-01';

    Description:
        cuDF handles: (1) computing the promo flag from p_type strings on the
        part table, (2) the lineitem<->part hash join on partkey. Triton handles
        the hot path: a single fused pass over the joined columns that filters
        on shipdate, computes revenue = price*(1-discount), and atomically
        accumulates both total revenue and promo revenue in one kernel. This
        replaces the multi-pass eager Torch implementation (mask alloc +
        gather + multiply + where + two reductions) with one memory-bound
        Triton scan.

    Params:
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Build small projection on part (promo flag only) before join to minimize bytes.
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO"),
    })

    joined = df_lineitem.merge(part_proj, left_on="l_partkey", right_on="p_partkey")

    shipdate_days = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    price = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    promo = torch.as_tensor(
        joined["p_type_is_promo"].astype("int8").to_cupy()
    )

    n = price.numel()
    out = torch.zeros(2, dtype=torch.float64, device=price.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q14_kernel[grid](
        price,
        discount,
        shipdate_days,
        promo,
        shipdate_lo_days,
        shipdate_hi_days,
        out,
        n,
    )

    total = float(out[0].item())
    promo_sum = float(out[1].item())
    return 100.0 * promo_sum / total
