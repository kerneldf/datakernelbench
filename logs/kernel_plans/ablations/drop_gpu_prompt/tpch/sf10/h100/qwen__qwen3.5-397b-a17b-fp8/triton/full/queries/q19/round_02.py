import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import triton
import triton.language as tl

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=4),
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
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load all required columns
    l_quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    l_extendedprice = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    l_discount = tl.load(l_discount_ptr + offs, mask=mask, other=0.0)
    p_brand_id = tl.load(p_brand_id_ptr + offs, mask=mask, other=0)
    p_container_grp = tl.load(p_container_grp_ptr + offs, mask=mask, other=0)
    p_size = tl.load(p_size_ptr + offs, mask=mask, other=0)

    # Condition 1: Brand#12, SM (grp=1), Qty 1-11, Size 1-5
    cond1 = (
        (p_brand_id == 12) &
        (p_container_grp == 1) &
        (l_quantity >= 1.0) & (l_quantity <= 11.0) &
        (p_size >= 1) & (p_size <= 5)
    )

    # Condition 2: Brand#23, MED (grp=2), Qty 10-20, Size 1-10
    cond2 = (
        (p_brand_id == 23) &
        (p_container_grp == 2) &
        (l_quantity >= 10.0) & (l_quantity <= 20.0) &
        (p_size >= 1) & (p_size <= 10)
    )

    # Condition 3: Brand#34, LG (grp=3), Qty 20-30, Size 1-15
    cond3 = (
        (p_brand_id == 34) &
        (p_container_grp == 3) &
        (l_quantity >= 20.0) & (l_quantity <= 30.0) &
        (p_size >= 1) & (p_size <= 15)
    )

    keep = cond1 | cond2 | cond3

    # Calculate revenue: l_extendedprice * (1 - l_discount)
    revenue = l_extendedprice * (1.0 - l_discount)
    
    # Zero out non-matching rows before sum
    revenue = tl.where(keep, revenue, 0.0)

    # Atomic add to output
    tl.atomic_add(out_ptr, tl.sum(revenue))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q19_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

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
    Description: TPC-H Q19 - Discounted Revenue with multi-disjunction predicates on part/lineitem join.
                 Optimized with Triton fused kernel for filter/project/aggregate to reduce HBM traffic.
                 cuDF is used for string filtering and join; Triton handles the numeric scan and aggregation.
    Params:
        brand1, brand2, brand3 (str): the three brand literals.
        shipinstruct (str): ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # 1. Pre-filter lineitem on shipmode/shipinstruct (common to all disjuncts)
    li_mask = (
        ((df_lineitem["l_shipmode"] == "AIR") | (df_lineitem["l_shipmode"] == "AIR REG"))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
    )
    li = df_lineitem[li_mask]

    # 2. Pre-filter part on brand set (common narrowing)
    part_mask = (
        (df_part["p_brand"] == brand1)
        | (df_part["p_brand"] == brand2)
        | (df_part["p_brand"] == brand3)
    )
    pt = df_part[part_mask]

    # 3. Encode part columns BEFORE join to reduce work on larger join result
    # Brand ID: Brand#12 -> 12, Brand#23 -> 23, Brand#34 -> 34
    pt_brand_id = (
        ((pt["p_brand"] == brand1).astype("int32") * 12) +
        ((pt["p_brand"] == brand2).astype("int32") * 23) +
        ((pt["p_brand"] == brand3).astype("int32") * 34)
    )

    # Container Group: SM->1, MED->2, LG->3
    sm_containers = ["SM CASE", "SM BOX", "SM PACK", "SM PKG"]
    md_containers = ["MED BAG", "MED BOX", "MED PKG", "MED PACK"]
    lg_containers = ["LG CASE", "LG BOX", "LG PACK", "LG PKG"]

    pt_container_grp = (
        (pt["p_container"].isin(sm_containers).astype("int32") * 1) +
        (pt["p_container"].isin(md_containers).astype("int32") * 2) +
        (pt["p_container"].isin(lg_containers).astype("int32") * 3)
    )

    # Add encoded columns to part df for join
    pt = pt.copy()
    pt["p_brand_id"] = pt_brand_id
    pt["p_container_grp"] = pt_container_grp

    # 4. Join
    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey")

    # 5. Convert to tensors
    # Use float64 for financial calculations to match reference precision
    l_quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_brand_id_t = torch.as_tensor(joined["p_brand_id"].to_cupy(), dtype=torch.int32)
    p_container_grp_t = torch.as_tensor(joined["p_container_grp"].to_cupy(), dtype=torch.int32)
    p_size_t = torch.as_tensor(joined["p_size"].to_cupy(), dtype=torch.int32)

    n = l_quantity_t.numel()
    out = torch.zeros(1, dtype=torch.float64, device=l_quantity_t.device)

    # 6. Launch Triton Kernel
    # Fused kernel performs filtering, revenue calculation, and summation in one pass
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q19_kernel[grid](
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        p_brand_id_t,
        p_container_grp_t,
        p_size_t,
        out,
        n,
    )

    return float(out.item())
