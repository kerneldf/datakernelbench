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
def _q19_kernel(
    l_quantity_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    p_brand_id_ptr,
    p_container_grp_ptr,
    p_size_ptr,
    brand12_id,
    brand23_id,
    brand34_id,
    sm_grp,
    md_grp,
    lg_grp,
    thresh_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Load thresholds: [qty1_lo, qty1_hi, size1_lo, size1_hi,
    #                   qty2_lo, qty2_hi, size2_lo, size2_hi,
    #                   qty3_lo, qty3_hi, size3_lo, size3_hi]
    qty1_lo = tl.load(thresh_ptr + 0)
    qty1_hi = tl.load(thresh_ptr + 1)
    size1_lo = tl.load(thresh_ptr + 2)
    size1_hi = tl.load(thresh_ptr + 3)
    qty2_lo = tl.load(thresh_ptr + 4)
    qty2_hi = tl.load(thresh_ptr + 5)
    size2_lo = tl.load(thresh_ptr + 6)
    size2_hi = tl.load(thresh_ptr + 7)
    qty3_lo = tl.load(thresh_ptr + 8)
    qty3_hi = tl.load(thresh_ptr + 9)
    size3_lo = tl.load(thresh_ptr + 10)
    size3_hi = tl.load(thresh_ptr + 11)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load filter columns (always needed for predicates)
    p_brand_id = tl.load(p_brand_id_ptr + offs, mask=mask, other=0).to(tl.int32)
    p_container_grp = tl.load(p_container_grp_ptr + offs, mask=mask, other=0).to(tl.int32)
    l_quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    p_size = tl.load(p_size_ptr + offs, mask=mask, other=0).to(tl.int32)

    # Evaluate three disjunct conditions
    cond1 = (
        (p_brand_id == brand12_id)
        & (p_container_grp == sm_grp)
        & (l_quantity >= qty1_lo)
        & (l_quantity <= qty1_hi)
        & (p_size >= size1_lo)
        & (p_size <= size1_hi)
    )
    cond2 = (
        (p_brand_id == brand23_id)
        & (p_container_grp == md_grp)
        & (l_quantity >= qty2_lo)
        & (l_quantity <= qty2_hi)
        & (p_size >= size2_lo)
        & (p_size <= size2_hi)
    )
    cond3 = (
        (p_brand_id == brand34_id)
        & (p_container_grp == lg_grp)
        & (l_quantity >= qty3_lo)
        & (l_quantity <= qty3_hi)
        & (p_size >= size3_lo)
        & (p_size <= size3_hi)
    )

    keep = cond1 | cond2 | cond3

    # Conditional load of expensive columns only for matching rows
    l_extendedprice = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0).to(tl.float64)
    l_discount = tl.load(l_discount_ptr + offs, mask=keep, other=0.0).to(tl.float64)

    # Compute revenue for matching rows
    revenue = l_extendedprice * (1.0 - l_discount)

    # Atomic add to output (fp64)
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, revenue, 0.0)))
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q19_triton_")
    path = os.path.join(tmpdir, "_q19_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q19_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q19(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    p_brand_id: torch.Tensor,
    p_container_grp: torch.Tensor,
    p_size: torch.Tensor,
    brand12_id: int,
    brand23_id: int,
    brand34_id: int,
    sm_grp: int,
    md_grp: int,
    lg_grp: int,
    thresholds: torch.Tensor,
) -> torch.Tensor:
    """
    Launch fused Triton kernel for Q19.
    
    GPU: Single fused kernel evaluates all predicates, projects revenue,
    and accumulates sum via atomic_add. Memory-bound optimization: one HBM pass
    for filter columns, conditional load for expensive columns.
    """
    n = l_quantity.numel()
    out = torch.zeros(1, dtype=torch.float64, device=l_quantity.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q19_kernel[grid](
        l_quantity,
        l_extendedprice,
        l_discount,
        p_brand_id,
        p_container_grp,
        p_size,
        brand12_id,
        brand23_id,
        brand34_id,
        sm_grp,
        md_grp,
        lg_grp,
        thresholds,
        out,
        n,
    )
    return out.squeeze(0)


def _query_core(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    p_brand_id: torch.Tensor,
    p_container_grp: torch.Tensor,
    p_size: torch.Tensor,
    brand12_id: int,
    brand23_id: int,
    brand34_id: int,
    sm_grp: int,
    md_grp: int,
    lg_grp: int,
) -> torch.Tensor:
    """
    Fused Triton kernel for Q19 revenue calculation.
    
    GPU: Single @triton.jit kernel replaces eager torch operations.
    - Evaluates all three disjunct conditions in registers
    - Conditional load of extendedprice/discount for matching rows only
    - Atomic sum accumulation (memory-bound optimization)
    
    Why faster: Fusion eliminates intermediate tensors and multiple kernel launches.
    Conditional loads reduce HBM traffic when selectivity is low.
    """
    # Thresholds: [qty1_lo, qty1_hi, size1_lo, size1_hi,
    #              qty2_lo, qty2_hi, size2_lo, size2_hi,
    #              qty3_lo, qty3_hi, size3_lo, size3_hi]
    thresholds = torch.tensor(
        [1.0, 11.0, 1.0, 5.0,    # cond1: qty 1-11, size 1-5
         10.0, 20.0, 1.0, 10.0,  # cond2: qty 10-20, size 1-10
         20.0, 30.0, 1.0, 15.0], # cond3: qty 20-30, size 1-15
        dtype=torch.float64,
        device=l_quantity.device,
    )
    
    return _launch_q19(
        l_quantity,
        l_extendedprice,
        l_discount,
        p_brand_id,
        p_container_grp,
        p_size,
        brand12_id,
        brand23_id,
        brand34_id,
        sm_grp,
        md_grp,
        lg_grp,
        thresholds,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL: SELECT sum(l_extendedprice * (1 - l_discount)) AS revenue FROM lineitem, part WHERE
         (p_partkey=l_partkey AND p_brand='Brand#12' AND p_container IN ('SM CASE','SM BOX','SM PACK','SM PKG')
          AND l_quantity BETWEEN 1 AND 11 AND p_size BETWEEN 1 AND 5
          AND l_shipmode IN ('AIR','AIR REG') AND l_shipinstruct='DELIVER IN PERSON')
         OR (... Brand#23, MED containers, qty 10-20, size 1-10 ...)
         OR (... Brand#34, LG containers, qty 20-30, size 1-15 ...).
    
    Description: TPC-H Q19 - Discounted Revenue with multi-disjunction predicates.
    - cuDF: Join lineitem and part on partkey, pre-filter on shipmode/shipinstruct/brand
    - GPU (Triton): Fused kernel evaluates all predicates, projects revenue, accumulates sum
    - Optimization: Single kernel pass with conditional loads reduces HBM traffic
    
    Params:
        brand1, brand2, brand3 (str): the three brand literals.
        shipinstruct (str): ship instruction literal.
    
    Returns:
        float: Total revenue sum.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Pre-filter lineitem on shipmode/shipinstruct (common to all disjuncts)
    li_mask = (
        ((df_lineitem["l_shipmode"] == "AIR") | (df_lineitem["l_shipmode"] == "AIR REG"))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
    )
    li = df_lineitem[li_mask]

    # Pre-filter part on brand set (common narrowing)
    part_mask = (
        (df_part["p_brand"] == brand1)
        | (df_part["p_brand"] == brand2)
        | (df_part["p_brand"] == brand3)
    )
    pt = df_part[part_mask]

    # Join on partkey
    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey")

    # Encode brand as integer id (12, 23, 34 for matching, 0 otherwise)
    brand12_id, brand23_id, brand34_id = 12, 23, 34
    p_brand_col = joined["p_brand"]
    b12 = (p_brand_col == brand1).astype("int32") * brand12_id
    b23 = (p_brand_col == brand2).astype("int32") * brand23_id
    b34 = (p_brand_col == brand3).astype("int32") * brand34_id
    p_brand_id = b12 + b23 + b34

    # Encode container into groups: 1=SM, 2=MED, 3=LG, 0=other
    sm_grp, md_grp, lg_grp = 1, 2, 3
    cont = joined["p_container"]
    sm_mask = (
        (cont == "SM CASE") | (cont == "SM BOX") | (cont == "SM PACK") | (cont == "SM PKG")
    ).astype("int32") * sm_grp
    md_mask = (
        (cont == "MED BAG") | (cont == "MED BOX") | (cont == "MED PKG") | (cont == "MED PACK")
    ).astype("int32") * md_grp
    lg_mask = (
        (cont == "LG CASE") | (cont == "LG BOX") | (cont == "LG PACK") | (cont == "LG PKG")
    ).astype("int32") * lg_grp
    p_container_grp = sm_mask + md_mask + lg_mask

    # Convert to GPU tensors (fp64 for aggregates, int32 for ids)
    l_quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_brand_id_t = torch.as_tensor(p_brand_id.to_cupy(), dtype=torch.int32)
    p_container_grp_t = torch.as_tensor(p_container_grp.to_cupy(), dtype=torch.int32)
    p_size_t = torch.as_tensor(joined["p_size"].to_cupy(), dtype=torch.int32)

    # Launch fused Triton kernel
    res = _query_core(
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        p_brand_id_t,
        p_container_grp_t,
        p_size_t,
        brand12_id,
        brand23_id,
        brand34_id,
        sm_grp,
        md_grp,
        lg_grp,
    )
    return float(res.item())
