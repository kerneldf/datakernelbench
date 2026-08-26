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
    l_partkey_ptr, l_quantity_ptr,
    valid_keys_ptr, n_valid,
    sum_qty_ptr, cnt_qty_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    # Binary search for partkey in valid_keys_ptr (sorted)
    # tl.searchsorted returns the leftmost insertion point
    idx = tl.searchsorted(valid_keys_ptr, partkey, side='left', lo=0, hi=n_valid)
    
    # Check if the index is valid and the key matches
    valid_mask = mask & (idx < n_valid)
    found_key = tl.load(valid_keys_ptr + idx, mask=valid_mask, other=-1)
    is_valid = valid_mask & (found_key == partkey)
    
    # Accumulate sum and count
    tl.atomic_add(sum_qty_ptr + idx, quantity, mask=is_valid)
    tl.atomic_add(cnt_qty_ptr + idx, 1.0, mask=is_valid)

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
    l_partkey_ptr, l_quantity_ptr, l_extendedprice_ptr,
    valid_keys_ptr, n_valid,
    avg_qty_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    
    # Binary search for partkey in valid_keys_ptr (sorted)
    idx = tl.searchsorted(valid_keys_ptr, partkey, side='left', lo=0, hi=n_valid)
    
    # Check if the index is valid and the key matches
    valid_mask = mask & (idx < n_valid)
    found_key = tl.load(valid_keys_ptr + idx, mask=valid_mask, other=-1)
    is_valid = valid_mask & (found_key == partkey)
    
    # Load average quantity for this part
    avg = tl.load(avg_qty_ptr + idx, mask=is_valid, other=0.0)
    thresh = 0.2 * avg
    
    # Filter: l_quantity < 0.2 * avg(l_quantity)
    keep = is_valid & (quantity < thresh)
    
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
    Optimized with Triton fused kernels to reduce HBM traffic (no intermediate masks/indices).
    """
    # Sort part_keys for binary search in kernel
    sorted_keys, _ = torch.sort(part_keys)
    n_valid = sorted_keys.numel()
    n_elements = l_partkey.numel()
    
    # Buffers for aggregation (dense index 0..n_valid-1)
    sum_qty = torch.zeros(n_valid, dtype=torch.float64, device=l_quantity.device)
    cnt_qty = torch.zeros(n_valid, dtype=torch.float64, device=l_quantity.device)
    
    # Launch Aggregation Kernel (Pass 1)
    # Computes sum(l_quantity) and count(l_quantity) per valid partkey
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._agg_kernel[grid](
        l_partkey, l_quantity,
        sorted_keys, n_valid,
        sum_qty, cnt_qty,
        n_elements,
    )
    
    # Compute averages on host (small tensor)
    # Avoid division by zero
    cnt_qty = torch.where(cnt_qty > 0, cnt_qty, torch.ones_like(cnt_qty))
    avg_qty = sum_qty / cnt_qty
    
    # Launch Final Sum Kernel (Pass 2)
    # Filters lineitems based on avg_qty and sums l_extendedprice
    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    _K._final_kernel[grid](
        l_partkey, l_quantity, l_extendedprice,
        sorted_keys, n_valid,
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
