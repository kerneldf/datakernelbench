import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk so @triton.jit compiles correctly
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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q19_kernel(
    qty_ptr,          # float64
    price_ptr,        # float64
    disc_ptr,         # float64
    brand_ptr,        # int32
    container_ptr,    # int32
    size_ptr,         # int32
    thresh_ptr,       # float64[6]: qty bounds [q1lo,q1hi, q2lo,q2hi, q3lo,q3hi]
    brand12_id: tl.constexpr,
    brand23_id: tl.constexpr,
    brand34_id: tl.constexpr,
    sm_grp: tl.constexpr,
    md_grp: tl.constexpr,
    lg_grp: tl.constexpr,
    size_hi1: tl.constexpr,
    size_hi2: tl.constexpr,
    size_hi3: tl.constexpr,
    out_ptr,          # float64[1]
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Load scalar thresholds from device memory (float64 tensors avoid fp32 cast)
    q1lo = tl.load(thresh_ptr + 0)
    q1hi = tl.load(thresh_ptr + 1)
    q2lo = tl.load(thresh_ptr + 2)
    q2hi = tl.load(thresh_ptr + 3)
    q3lo = tl.load(thresh_ptr + 4)
    q3hi = tl.load(thresh_ptr + 5)

    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load cheap int columns first (brand, container, size) – used for filter
    brand     = tl.load(brand_ptr     + offs, mask=mask, other=0)
    container = tl.load(container_ptr + offs, mask=mask, other=0)
    size      = tl.load(size_ptr      + offs, mask=mask, other=0)
    qty       = tl.load(qty_ptr       + offs, mask=mask, other=0.0)

    # Condition 1: Brand#12, SM containers, qty 1-11, size 1-5
    cond1 = (
        mask
        & (brand == brand12_id)
        & (container == sm_grp)
        & (qty >= q1lo) & (qty <= q1hi)
        & (size >= 1) & (size <= size_hi1)
    )
    # Condition 2: Brand#23, MED containers, qty 10-20, size 1-10
    cond2 = (
        mask
        & (brand == brand23_id)
        & (container == md_grp)
        & (qty >= q2lo) & (qty <= q2hi)
        & (size >= 1) & (size <= size_hi2)
    )
    # Condition 3: Brand#34, LG containers, qty 20-30, size 1-15
    cond3 = (
        mask
        & (brand == brand34_id)
        & (container == lg_grp)
        & (qty >= q3lo) & (qty <= q3hi)
        & (size >= 1) & (size <= size_hi3)
    )

    keep = cond1 | cond2 | cond3

    # Conditional load of expensive fp64 columns only for matching rows
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc  = tl.load(disc_ptr  + offs, mask=keep, other=0.0)

    revenue = tl.where(keep, price * (1.0 - disc), 0.0)
    tl.atomic_add(out_ptr, tl.sum(revenue))
'''


def _load_kernels():
    """Write Triton kernel source to a temp file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q19_triton_")
    path = os.path.join(tmpdir, "_q19_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q19_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()  # compile at import time


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------
def _launch_q19(
    qty: torch.Tensor,
    price: torch.Tensor,
    disc: torch.Tensor,
    brand: torch.Tensor,
    container: torch.Tensor,
    size: torch.Tensor,
) -> torch.Tensor:
    """
    Fused Triton kernel launch for TPC-H Q19.

    Runs on GPU: one pass over joined columns, filters three disjuncts,
    accumulates revenue via atomic_add into a scalar fp64 output.
    Memory-bound hot path: ~6 int32 + 3 fp64 loads, fused into a single kernel.
    """
    n = qty.numel()
    out = torch.zeros(1, dtype=torch.float64, device=qty.device)

    # Pack quantity bounds as fp64 device tensor to avoid precision issues
    thresh = torch.tensor(
        [1.0, 11.0,   # cond1 qty bounds
         10.0, 20.0,  # cond2 qty bounds
         20.0, 30.0], # cond3 qty bounds
        dtype=torch.float64, device=qty.device,
    )

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    _K._q19_kernel[grid](
        qty, price, disc, brand, container, size,
        thresh,
        12,   # brand12_id constexpr
        23,   # brand23_id constexpr
        34,   # brand34_id constexpr
        1,    # sm_grp
        2,    # md_grp
        3,    # lg_grp
        5,    # size_hi1
        10,   # size_hi2
        15,   # size_hi3
        out,
        n,
    )
    return out.squeeze(0)


# ---------------------------------------------------------------------------
# run_query
# ---------------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM lineitem, part
        WHERE
          (p_partkey = l_partkey AND p_brand = 'Brand#12'
           AND p_container IN ('SM CASE','SM BOX','SM PACK','SM PKG')
           AND l_quantity BETWEEN 1 AND 11 AND p_size BETWEEN 1 AND 5
           AND l_shipmode IN ('AIR','AIR REG')
           AND l_shipinstruct = 'DELIVER IN PERSON')
          OR
          (p_partkey = l_partkey AND p_brand = 'Brand#23'
           AND p_container IN ('MED BAG','MED BOX','MED PKG','MED PACK')
           AND l_quantity BETWEEN 10 AND 20 AND p_size BETWEEN 1 AND 10
           AND l_shipmode IN ('AIR','AIR REG')
           AND l_shipinstruct = 'DELIVER IN PERSON')
          OR
          (p_partkey = l_partkey AND p_brand = 'Brand#34'
           AND p_container IN ('LG CASE','LG BOX','LG PACK','LG PKG')
           AND l_quantity BETWEEN 20 AND 30 AND p_size BETWEEN 1 AND 15
           AND l_shipmode IN ('AIR','AIR REG')
           AND l_shipinstruct = 'DELIVER IN PERSON');

    Description:
        TPC-H Q19 – Discounted Revenue with multi-disjunction predicates on
        a part/lineitem hash join.

        Split of work:
        * cuDF (on GPU, low-level): string pre-filters on lineitem
          (shipmode ∈ {AIR, AIR REG}, shipinstruct = 'DELIVER IN PERSON') and
          part (brand ∈ {brand1, brand2, brand3}); hash join; integer encoding
          of brand and container group.  These are string-heavy ops that cuDF
          handles efficiently.
        * Triton fused kernel (memory-bound hot path): one single pass over
          6 int32/fp64 columns from the joined table.  Predicates are evaluated
          in registers, expensive fp64 columns (price, discount) are loaded
          conditionally (mask= keep) to save HBM bandwidth when selectivity is
          low.  `tl.atomic_add` accumulates the scalar result.

        Why faster than reference:
        - Reference eager path launches ~15 separate CUDA kernels for boolean
          masks + arithmetic.  The Triton kernel fuses filter + project +
          reduce into one launch, eliminating intermediate temporaries and
          HBM round-trips.
        - Conditional loads of price/discount avoid reading those wide fp64
          columns for rows that fail the cheaper int32 predicates.
        - autotune selects optimal BLOCK_SIZE / num_warps for the H100.

    Params:
        tables      : dict mapping table names to cuDF DataFrames.
        brand1      : first brand literal  (default 'Brand#12').
        brand2      : second brand literal (default 'Brand#23').
        brand3      : third brand literal  (default 'Brand#34').
        shipinstruct: ship instruction literal (default 'DELIVER IN PERSON').
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # ------------------------------------------------------------------
    # cuDF path: string pre-filters + join (GPU, cuDF kernels)
    # ------------------------------------------------------------------

    # Filter lineitem: shipmode ∈ {AIR, AIR REG} and shipinstruct match
    li_mode_mask = (
        (df_lineitem["l_shipmode"] == "AIR")
        | (df_lineitem["l_shipmode"] == "AIR REG")
    )
    li_instruct_mask = df_lineitem["l_shipinstruct"] == shipinstruct
    li = df_lineitem[li_mode_mask & li_instruct_mask][
        ["l_partkey", "l_quantity", "l_extendedprice", "l_discount"]
    ]

    # Filter part: only rows with one of the three target brands
    pt_mask = (
        (df_part["p_brand"] == brand1)
        | (df_part["p_brand"] == brand2)
        | (df_part["p_brand"] == brand3)
    )
    pt = df_part[pt_mask][["p_partkey", "p_brand", "p_container", "p_size"]]

    # Hash join on partkey
    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey")

    if len(joined) == 0:
        return 0.0

    # ------------------------------------------------------------------
    # Encode brand → integer id (12 / 23 / 34)
    # ------------------------------------------------------------------
    p_brand_col = joined["p_brand"]
    b12 = (p_brand_col == brand1).astype("int32") * 12
    b23 = (p_brand_col == brand2).astype("int32") * 23
    b34 = (p_brand_col == brand3).astype("int32") * 34
    brand_encoded = b12 + b23 + b34  # cudf Series, int32

    # ------------------------------------------------------------------
    # Encode container → group id (1=SM, 2=MED, 3=LG, 0=other)
    # ------------------------------------------------------------------
    cont = joined["p_container"]
    sm_mask = (
        (cont == "SM CASE") | (cont == "SM BOX")
        | (cont == "SM PACK") | (cont == "SM PKG")
    ).astype("int32") * 1
    md_mask = (
        (cont == "MED BAG") | (cont == "MED BOX")
        | (cont == "MED PKG") | (cont == "MED PACK")
    ).astype("int32") * 2
    lg_mask = (
        (cont == "LG CASE") | (cont == "LG BOX")
        | (cont == "LG PACK") | (cont == "LG PKG")
    ).astype("int32") * 3
    container_grp = sm_mask + md_mask + lg_mask  # cudf Series, int32

    # ------------------------------------------------------------------
    # Transfer columns to PyTorch tensors (zero-copy via DLPack/CuPy)
    # ------------------------------------------------------------------
    qty    = torch.as_tensor(joined["l_quantity"].to_cupy(),      dtype=torch.float64)
    price  = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc   = torch.as_tensor(joined["l_discount"].to_cupy(),      dtype=torch.float64)
    brand  = torch.as_tensor(brand_encoded.to_cupy(),             dtype=torch.int32)
    cgrp   = torch.as_tensor(container_grp.to_cupy(),             dtype=torch.int32)
    size   = torch.as_tensor(joined["p_size"].to_cupy(),          dtype=torch.int32)

    # ------------------------------------------------------------------
    # Fused Triton kernel: filter + project + reduce (one HBM pass)
    # ------------------------------------------------------------------
    result = _launch_q19(qty, price, disc, brand, cgrp, size)
    return float(result.item())
