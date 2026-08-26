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
    date_lo: tl.int32,
    date_hi: tl.int32,
    thresh_ptr,
    out_ptr,
    n_elements: tl.int32,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + project + reduce kernel for TPC-H Q6.
    One pass over HBM:
      1. Load cheap columns (shipdate int32, discount f64, quantity f64) — needed for predicates.
      2. Evaluate all predicates in registers.
      3. Conditionally load extendedprice only for passing rows (mask=keep) to save bandwidth.
      4. Compute price * discount in registers; block-reduce via tl.sum; tl.atomic_add to global.
    Thresholds (disc_lo, disc_hi, qty_hi) are loaded from a tiny fp64 device tensor to avoid
    fp32 truncation that would occur if passed as Python floats.
    """
    # Load scalar thresholds from device memory (fp64 precision)
    disc_lo = tl.load(thresh_ptr)
    disc_hi = tl.load(thresh_ptr + 1)
    qty_hi  = tl.load(thresh_ptr + 2)

    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load cheap predicate columns first
    # shipdate: int32; OOB lanes get date_hi so they fail date_lo <= x < date_hi
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi).to(tl.int32)
    # discount: OOB gets 0.0 -> fails disc_lo > 0
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    # quantity: OOB gets qty_hi -> fails quantity < qty_hi
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=qty_hi)

    keep = (
        mask
        & (shipdate >= date_lo)
        & (shipdate < date_hi)
        & (discount >= disc_lo)
        & (discount <= disc_hi)
        & (quantity < qty_hi)
    )

    # Conditional load: only fetch extendedprice for rows passing all predicates
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)

    # Block-local reduce then atomic add to global accumulator
    contrib = tl.where(keep, price * discount, 0.0)
    tl.atomic_add(out_ptr, tl.sum(contrib))
'''


def _load_kernels():
    """Write _KERNEL_SOURCE to a temp file and load it as a module."""
    tmpdir = tempfile.mkdtemp(prefix="q6_triton_")
    path = os.path.join(tmpdir, "_q6_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q6_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Compile / cache kernels at module import time (before first run_query call)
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
    SQL:
        SELECT sum(l_extendedprice * l_discount) AS revenue
        FROM lineitem
        WHERE l_shipdate >= CAST('1994-01-01' AS date)
          AND l_shipdate < CAST('1995-01-01' AS date)
          AND l_discount BETWEEN 0.05 AND 0.07
          AND l_quantity < 24;

    Description:
        TPC-H Q6 — forecast revenue increase from eliminating discounts.

        Hot path: one fused Triton kernel (_q6_fused_kernel) performs
        filter → conditional project → block reduce → global atomic_add
        in a single HBM pass over ~60M lineitem rows.

        Why faster than reference:
        - Single kernel vs. reference's eager mask + indexed gather + multiply + sum
          (3–4 separate PyTorch kernel launches, each touching full columns).
        - Conditional load of extendedprice (most expensive column) only for qualifying
          rows, saving ~bandwidth proportional to (1 - selectivity).
        - Autotune selects optimal BLOCK_SIZE / num_warps / num_stages for H100 HBM3.
        - Scalar thresholds packed in fp64 device tensor to avoid precision drift.
        - cuDF used only for initial column extraction (zero-copy via to_cupy).

    Params:
        tables      : dict with key "lineitem" as cudf.DataFrame.
        shipdate_lo : inclusive lower bound ship date (string, ISO format).
        shipdate_hi : exclusive upper bound ship date (string, ISO format).
        discount_lo : inclusive lower bound discount.
        discount_hi : inclusive upper bound discount.
        quantity_hi : exclusive upper bound quantity.

    Returns:
        float: sum(l_extendedprice * l_discount) for qualifying rows.
    """
    df = tables["lineitem"]

    # Convert date strings to int32 epoch-days (matching column encoding)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Zero-copy cuDF → CuPy → Torch (all columns stay on GPU)
    price = torch.as_tensor(
        df["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    discount = torch.as_tensor(
        df["l_discount"].to_cupy(), dtype=torch.float64
    )
    quantity = torch.as_tensor(
        df["l_quantity"].to_cupy(), dtype=torch.float64
    )
    # shipdate: datetime64[s] -> int64 seconds -> divide by 86400 -> int32 days
    shipdate_days = torch.as_tensor(
        (df["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    )

    n = price.numel()
    dev = price.device

    # Output accumulator (reset_to_zero handled by autotune decorator)
    out = torch.zeros(1, dtype=torch.float64, device=dev)

    # Pack fp64 thresholds in a device tensor to prevent fp32 truncation
    thresh = torch.tensor(
        [discount_lo, discount_hi, quantity_hi],
        dtype=torch.float64,
        device=dev,
    )

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    _K._q6_fused_kernel[grid](
        price,
        discount,
        quantity,
        shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        thresh,
        out,
        n,
    )

    return float(out.item())
