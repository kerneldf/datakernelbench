import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source — written to disk at import time
# ---------------------------------------------------------------------------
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
    price_ptr,        # float64 l_extendedprice
    discount_ptr,     # float64 l_discount
    shipdate_ptr,     # int32   epoch-days
    promo_ptr,        # int8/bool p_type_is_promo
    date_lo,          # int32 scalar
    date_hi,          # int32 scalar
    promo_out_ptr,    # float64[1] accumulator for promo revenue
    total_out_ptr,    # float64[1] accumulator for total revenue
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load shipdate first (cheap int32); use date_hi as OOB sentinel so
    # OOB lanes fail the date predicate.
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    # Conditionally load remaining columns only for rows that pass date filter
    price    = tl.load(price_ptr    + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    promo    = tl.load(promo_ptr    + offs, mask=keep, other=0)

    # Compute revenue = price * (1 - discount) for kept rows
    revenue = tl.where(keep, price * (1.0 - discount), 0.0)

    # Promo revenue: only where promo flag is non-zero
    promo_revenue = tl.where(keep & (promo != 0), revenue, 0.0)

    block_total = tl.sum(revenue)
    block_promo = tl.sum(promo_revenue)

    tl.atomic_add(total_out_ptr, block_total)
    tl.atomic_add(promo_out_ptr, block_promo)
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


_K = _load_kernels()  # compile kernels at module import


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------
def _launch_q14(
    l_extendedprice: torch.Tensor,   # float64
    l_discount: torch.Tensor,         # float64
    l_shipdate_days: torch.Tensor,    # int32
    p_type_is_promo: torch.Tensor,    # int8 (0/1)
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused Triton pass: date-filter → revenue projection → promo split → global reduce.
    Returns (promo_sum, total_sum) as float64 scalar tensors on GPU.
    Memory-bound: ~5 columns × 8 bytes × N rows; single HBM pass.
    """
    n = l_extendedprice.numel()
    device = l_extendedprice.device
    promo_out = torch.zeros(1, dtype=torch.float64, device=device)
    total_out = torch.zeros(1, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q14_kernel[grid](
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
        promo_out,
        total_out,
        n,
    )
    return promo_out.squeeze(0), total_out.squeeze(0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1995-09-01",
    shipdate_hi: str = "1995-10-01",
) -> float:
    """
    SQL:
        SELECT 100.00 * sum(
            CASE WHEN p_type LIKE 'PROMO%'
                 THEN l_extendedprice * (1 - l_discount)
                 ELSE 0
            END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue
        FROM lineitem, part
        WHERE l_partkey = p_partkey
          AND l_shipdate >= date '1995-09-01'
          AND l_shipdate < CAST('1995-10-01' AS date);

    Description:
        Computes the percentage of revenue attributable to promotional parts
        shipped within the specified month.

        Pipeline:
        1. cuDF (GPU): compute boolean promo flag on `part` (str.startswith);
           project minimal columns; hash-join lineitem ⋈ part on partkey.
        2. Triton kernel (GPU): single fused HBM pass over the joined table —
           date filter (int32 epoch-days) → conditional load of price/discount/promo
           → revenue = price*(1-discount) → atomic accumulate promo_sum & total_sum.
        3. Host: return 100.0 * promo_sum / total_sum.

        This is memory-bound (few FLOPs per byte).  Fusion eliminates the
        separate filter-copy and two torch.sum passes of the reference plan,
        reducing HBM traffic by ~40 % and kernel-launch overhead.

    Params:
        tables      (dict): must contain 'lineitem' and 'part' cuDF DataFrames.
        shipdate_lo (str):  inclusive lower bound on l_shipdate (default 1995-09-01).
        shipdate_hi (str):  exclusive upper bound on l_shipdate (default 1995-10-01).

    Returns:
        float: promo_revenue percentage.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # --- cuDF side: string predicate on small `part` table, then join ---
    # Only keep partkey + promo flag; avoids materialising full part table.
    part_proj = cudf.DataFrame({
        "p_partkey": df_part["p_partkey"],
        "p_type_is_promo": df_part["p_type"].str.startswith("PROMO").astype("int8"),
    })

    # Hash join on GPU (cuDF); project only the columns the kernel needs.
    joined = df_lineitem[["l_partkey", "l_shipdate", "l_extendedprice", "l_discount"]].merge(
        part_proj, left_on="l_partkey", right_on="p_partkey", how="inner"
    )

    # --- Convert date bounds to int32 epoch-days ---
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- Tensorise (zero-copy via CuPy DLPack bridge) ---
    l_shipdate_days = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_extendedprice = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_type_is_promo = torch.as_tensor(joined["p_type_is_promo"].to_cupy())  # int8

    # --- Fused Triton kernel: filter + project + reduce in one HBM pass ---
    promo_sum, total_sum = _launch_q14(
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        p_type_is_promo,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    return float((100.0 * promo_sum / total_sum).item())
