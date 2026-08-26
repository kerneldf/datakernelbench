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
    quantity_ptr,
    extendedprice_ptr,
    discount_ptr,
    cond_id_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    cond_id = tl.load(cond_id_ptr + offs, mask=mask, other=0)
    
    # Evaluate quantity bounds based on which part group the row belongs to
    valid1 = (cond_id == 1) & (qty >= 1.0) & (qty <= 11.0)
    valid2 = (cond_id == 2) & (qty >= 10.0) & (qty <= 20.0)
    valid3 = (cond_id == 3) & (qty >= 20.0) & (qty <= 30.0)
    
    keep = mask & (valid1 | valid2 | valid3)
    
    # Conditional load of price and discount to save bandwidth for filtered rows
    price = tl.load(extendedprice_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    
    revenue = tl.where(keep, price * (1.0 - discount), 0.0)
    
    tl.atomic_add(out_ptr, tl.sum(revenue))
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
        WHERE (p_partkey = l_partkey AND p_brand = 'Brand#12' 
               AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
               AND l_quantity >= 1 AND l_quantity <= 11 AND p_size BETWEEN 1 AND 5
               AND l_shipmode IN ('AIR', 'AIR REG') AND l_shipinstruct = 'DELIVER IN PERSON')
           OR (... Brand#23 ...)
           OR (... Brand#34 ...);
           
    Description: 
        TPC-H Q19 - Discounted Revenue.
        Filters parts by the three disjoint attribute sets (brand, size, container) completely within cuDF 
        and assigns a condition ID prior to joining. 
        Pre-filters lineitem with global bounds to reduce the table size.
        After joining the highly-reduced tables, passes the tensors to a fused Triton kernel 
        to evaluate the condition-specific quantity bounds and globally accumulate the final revenue.
        
    Params:
        brand1, brand2, brand3 (str): the three brand literals.
        shipinstruct (str): ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    sm_containers = ["SM CASE", "SM BOX", "SM PACK", "SM PKG"]
    md_containers = ["MED BAG", "MED BOX", "MED PKG", "MED PACK"]
    lg_containers = ["LG CASE", "LG BOX", "LG PACK", "LG PKG"]
    
    p = df_part
    # Pre-evaluate part conditions (these are disjoint)
    mask1 = (p["p_brand"] == brand1) & (p["p_size"] >= 1) & (p["p_size"] <= 5) & p["p_container"].isin(sm_containers)
    mask2 = (p["p_brand"] == brand2) & (p["p_size"] >= 1) & (p["p_size"] <= 10) & p["p_container"].isin(md_containers)
    mask3 = (p["p_brand"] == brand3) & (p["p_size"] >= 1) & (p["p_size"] <= 15) & p["p_container"].isin(lg_containers)
    
    p_valid_mask = mask1 | mask2 | mask3
    valid_p = p[p_valid_mask].copy()
    
    # Assign a condition ID based on the matching brand
    c_id = cudf.Series(0, index=valid_p.index, dtype="int32")
    c_id[valid_p["p_brand"] == brand1] = 1
    c_id[valid_p["p_brand"] == brand2] = 2
    c_id[valid_p["p_brand"] == brand3] = 3
    valid_p["cond_id"] = c_id
    
    # Project part table down to only required join keys and IDs
    valid_p = valid_p[["p_partkey", "cond_id"]]
    
    # Pre-filter lineitem globally across all 3 conditions
    li_mask = (
        df_lineitem["l_shipmode"].isin(["AIR", "AIR REG"]) 
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
        & (df_lineitem["l_quantity"] >= 1.0)
        & (df_lineitem["l_quantity"] <= 30.0)
    )
    valid_li = df_lineitem[li_mask]
    
    # Inner join leaves us with mostly valid rows
    joined = valid_li.merge(valid_p, left_on="l_partkey", right_on="p_partkey", how="inner")
    
    n = len(joined)
    if n == 0:
        return 0.0
        
    quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    extendedprice_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    cond_id_t = torch.as_tensor(joined["cond_id"].to_cupy(), dtype=torch.int32)
    
    out = torch.zeros(1, dtype=torch.float64, device=quantity_t.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q19_kernel[grid](
        quantity_t, extendedprice_t, discount_t, cond_id_t,
        out, n
    )
    
    return float(out.item())
