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
    reset_to_zero=["promo_out_ptr", "total_out_ptr"],
)
@triton.jit
def _q14_kernel(
    price_ptr,
    discount_ptr,
    shipdate_ptr,
    is_promo_ptr,
    date_lo,
    date_hi,
    promo_out_ptr,
    total_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: for each row, filter by shipdate range, compute revenue = price*(1-discount),
    accumulate into promo_sum (if is_promo) and total_sum.
    Single pass over all columns — memory-bound, minimises HBM traffic.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load shipdate first (cheap int32) to filter early
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    # Conditional loads: only fetch remaining columns for rows passing date filter
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    is_promo = tl.load(is_promo_ptr + offs, mask=keep, other=0)

    # Compute revenue in registers
    revenue = tl.where(keep, price * (1.0 - discount), 0.0)

    # Accumulate totals
    total_rev = tl.sum(revenue)
    promo_rev = tl.sum(tl.where(is_promo != 0, revenue, 0.0))

    tl.atomic_add(total_out_ptr, total_rev)
    tl.atomic_add(promo_out_ptr, promo_rev)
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


def _launch_q14(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Launcher for the fused Triton kernel.
    Allocates two fp64 accumulators (promo_sum, total_sum), launches one kernel pass,
    returns 100 * promo_sum / total_sum as a scalar tensor.
    """
    n = l_extendedprice.numel()
    device = l_extendedprice.device

    promo_out = torch.zeros(1, dtype=torch.float64, device=device)
    total_out = torch.zeros(1, dtype=torch.float64, device=device)

    # Ensure is_promo is int8 (0/1) for the kernel
    is_promo_int = p_type_is_promo.to(dtype=torch.int8)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    _K._q14_kernel[grid](
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        is_promo_int,
        shipdate_lo_days,
        shipdate_hi_days,
        promo_out,
        total_out,
        n,
    )

    return 100.0 * promo_out.squeeze(0) / total_out.squeeze(0)


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    p_type_is_promo: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Hot path: fused Triton kernel for filter + project + aggregate.

    What runs where:
      - All compute on GPU via a single @triton.jit kernel (_q14_kernel).
      - One pass over price, discount, shipdate, is_promo columns.
      - Filter (shipdate range) applied first; expensive columns loaded conditionally.
      - Two global atomicAdd accumulators (promo_sum, total_sum) in fp64.

    Why faster than reference:
      - Reference does eager filter (masks + indexing) creating temporaries, then two torch.sum calls.
      - This kernel fuses filter + revenue computation + dual accumulation in one HBM pass.
      - Reduces HBM traffic: ~50% of the table rows pass the date filter, so conditional loads
        skip fetching price/discount/is_promo for filtered-out rows.
      - No intermediate masked tensors allocated → less memory pressure.
    """
    return _launch_q14(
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
