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
    reset_to_zero=["sum_qty_ptr", "cnt_qty_ptr"],
)
@triton.jit
def _agg_kernel(
    idx_ptr, l_quantity_ptr, valid_mask_ptr,
    sum_qty_ptr, cnt_qty_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    is_valid = tl.load(valid_mask_ptr + offs, mask=mask, other=0).to(tl.int32)
    
    # Convert valid mask to boolean for atomic operations
    valid_cond = is_valid != 0
    
    # Only accumulate for valid (matching partkey) rows
    tl.atomic_add(sum_qty_ptr + idx, quantity, mask=valid_cond & mask)
    tl.atomic_add(cnt_qty_ptr + idx, 1.0, mask=valid_cond & mask)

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
def _final_kernel(
    idx_ptr, l_quantity_ptr, l_extendedprice_ptr, valid_mask_ptr,
    avg_qty_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    is_valid = tl.load(valid_mask_ptr + offs, mask=mask, other=0).to(tl.int32)
    
    # Convert valid mask to boolean
    valid_cond = is_valid != 0
    
    # Load average quantity for this part
    avg = tl.load(avg_qty_ptr + idx, mask=valid_cond & mask, other=0.0)
    thresh = 0.2 * avg
    
    # Filter: valid AND l_quantity < 0.2 * avg(l_quantity)
    keep = valid_cond & mask & (quantity < thresh)
    
    # Accumulate extended price
    tl.atomic_add(out_ptr, price, mask=keep)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute TPC-H Q17: sum(l_extendedprice)/7.0 where l_quantity < 0.2 * avg(l_quantity) over parts
    matching brand/container filters, grouped by partkey.
    Optimized with Triton fused kernels to reduce HBM traffic (fused agg + fused filter/sum).
    Index mapping (searchsorted) done on host via PyTorch for efficiency.
    """
    # Sort part_keys for binary search
    sorted_keys, _ = torch.sort(part_keys)
    n_valid = sorted_keys.numel()
    n_elements = l_partkey.numel()
    
    # Host: compute index mapping (like reference)
    idx = torch.searchsorted(sorted_keys, l_partkey)
    idx_clamped = torch.clamp(idx, max=n_valid - 1).to(torch.int32)
    in_part = (sorted_keys[idx_clamped] == l_partkey).to(torch.int32)
    
    # Buffers for aggregation (dense index 0..n_valid-1)
    sum_qty = torch.zeros(n_valid, dtype=torch.float64, device=l_quantity.device)
    cnt_qty = torch.zeros(n_valid, dtype=torch.float64, device=l_quantity.device)
    
    # Launch Aggregation Kernel (Pass 1) - fused: load idx, qty, mask -> atomic_add sum/cnt
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._agg_kernel[grid](
        idx_clamped, l_quantity, in_part,
        sum_qty, cnt_qty,
        n_elements,
    )
    
    # Compute averages on host (small tensor)
    cnt_qty = torch.where(cnt_qty > 0, cnt_qty, torch.ones_like(cnt_qty))
    avg_qty = sum_qty / cnt_qty
    
    # Launch Final Sum Kernel (Pass 2) - fused: load idx, qty, price, mask, avg -> filter -> atomic_add
    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    _K._final_kernel[grid](
        idx_clamped, l_quantity, l_extendedprice, in_part,
        avg_qty,
        out,
        n_elements,
    )
    
    return out.squeeze(0) / 7.0


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand_val: str = "Brand#23",
    container_val: str = "MED BOX",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice) / 7.0 AS avg_yearly
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND p_brand = 'Brand#23'
          AND p_container = 'MED BOX'
          AND l_quantity < (SELECT 0.2 * avg(l_quantity)
                            FROM lineitem
                            WHERE l_partkey = p_partkey);
    Description: TPC-H Q17. Computes the small-quantity order revenue average for parts of a
        given brand and container. Correlated subquery is evaluated as a grouped average over
        all lineitems for each filtered partkey.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter the part table first
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
