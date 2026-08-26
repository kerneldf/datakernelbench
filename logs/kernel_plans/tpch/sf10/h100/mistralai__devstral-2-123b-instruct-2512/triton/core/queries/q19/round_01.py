import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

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
    l_qty_ptr, l_ext_ptr, l_disc_ptr,
    p_brand_id_ptr, p_cont_grp_ptr, p_size_ptr,
    thresh_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Load scalar thresholds (packed in one small 32-byte device tensor)
    brand12 = tl.load(thresh_ptr)
    brand23 = tl.load(thresh_ptr + 1)
    brand34 = tl.load(thresh_ptr + 2)
    sm_grp = tl.load(thresh_ptr + 3)
    md_grp = tl.load(thresh_ptr + 4)
    lg_grp = tl.load(thresh_ptr + 5)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    l_qty = tl.load(l_qty_ptr + offs, mask=mask, other=0.0)
    l_ext = tl.load(l_ext_ptr + offs, mask=mask, other=0.0)
    l_disc = tl.load(l_disc_ptr + offs, mask=mask, other=0.0)
    p_brand = tl.load(p_brand_id_ptr + offs, mask=mask, other=0)
    p_cont = tl.load(p_cont_grp_ptr + offs, mask=mask, other=0)
    p_size = tl.load(p_size_ptr + offs, mask=mask, other=0)

    cond1 = mask & (p_brand == brand12) & (p_cont == sm_grp) & (l_qty >= 1.0) & (l_qty <= 11.0) & (p_size >= 1) & (p_size <= 5)
    cond2 = mask & (p_brand == brand23) & (p_cont == md_grp) & (l_qty >= 10.0) & (l_qty <= 20.0) & (p_size >= 1) & (p_size <= 10)
    cond3 = mask & (p_brand == brand34) & (p_cont == lg_grp) & (l_qty >= 20.0) & (l_qty <= 30.0) & (p_size >= 1) & (p_size <= 15)
    keep = cond1 | cond2 | cond3
    rev = tl.where(keep, l_ext * (1.0 - l_disc), 0.0)
    acc = tl.sum(rev)
    tl.atomic_add(out_ptr, acc)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix='q19_triton_')
    src = os.path.join(tmpdir, '_q19_kernel.py')
    with open(src, 'w') as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(src)
    spec = importlib.util.spec_from_file_location('_q19_kernel', src)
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
    Params:
        brand1, brand2, brand3 (str): the three brand literals.
        shipinstruct (str): ship instruction literal.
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

    # Encode brand as integer id
    brand12_id, brand23_id, brand34_id = 12, 23, 34
    p_brand_col = joined["p_brand"]
    b12 = (p_brand_col == brand1).astype("int32") * brand12_id
    b23 = (p_brand_col == brand2).astype("int32") * brand23_id
    b34 = (p_brand_col == brand3).astype("int32") * brand34_id
    brand_encoded = b12 + b23 + b34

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
    container_grp = sm_mask + md_mask + lg_mask

    l_quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    p_brand_id_t = torch.as_tensor(brand_encoded.to_cupy(), dtype=torch.int32)
    p_container_grp_t = torch.as_tensor(container_grp.to_cupy(), dtype=torch.int32)
    p_size_t = torch.as_tensor(joined["p_size"].to_cupy(), dtype=torch.int32)

    n = l_quantity_t.numel()
    out = torch.zeros(1, dtype=torch.float64, device=l_quantity_t.device)
    thresh = torch.tensor(
        [brand12_id, brand23_id, brand34_id, sm_grp, md_grp, lg_grp],
        dtype=torch.int32, device=out.device,
    )
    grid = lambda meta : (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q19_kernel[grid](
        l_quantity_t, l_extendedprice_t, l_discount_t,
        p_brand_id_t, p_container_grp_t, p_size_t,
        thresh, out, n,
    )
    return float(out.item())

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
    n = l_quantity.numel()
    out = torch.zeros(1, dtype=torch.float64, device=l_quantity.device)
    thresh = torch.tensor(
        [brand12_id, brand23_id, brand34_id, sm_grp, md_grp, lg_grp],
        dtype=torch.int32, device=out.device,
    )
    grid = lambda meta : (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q19_kernel[grid](
        l_quantity, l_extendedprice, l_discount,
        p_brand_id, p_container_grp, p_size,
        thresh, out, n,
    )
    return out.squeeze(0)
