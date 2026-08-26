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

@triton.jit
def _q17_fused_kernel(
    l_partkey_ptr, l_quantity_ptr, l_extendedprice_ptr,
    part_keys_ptr, avg_qty_ptr,
    n_parts, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load partkey
    l_partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=-1)
    
    # Binary search in sorted part_keys (log2(2M) ~ 21 iterations)
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], n_parts, dtype=tl.int64)
    
    for _ in tl.static_range(0, 21):
        mid = (lo + hi) // 2
        mid_val = tl.load(part_keys_ptr + mid, mask=mid < n_parts, other=0)
        lo = tl.where(mid_val <= l_partkey, mid, lo)
        hi = tl.where(mid_val <= l_partkey, hi, mid)
    
    idx = hi
    # Manual clamp for int64
    idx = tl.where(idx < 0, tl.zeros([BLOCK_SIZE], dtype=tl.int64), idx)
    idx = tl.where(idx >= n_parts, tl.full([BLOCK_SIZE], n_parts - 1, dtype=tl.int64), idx)
    
    # Check if partkey matches
    part_val = tl.load(part_keys_ptr + idx, mask=idx < n_parts, other=-1)
    found = part_val == l_partkey
    
    # Load quantity and price for all rows
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    
    # Load average quantity for this partkey (only for found rows)
    idx_safe = tl.where(found & mask, idx, tl.zeros([BLOCK_SIZE], dtype=tl.int64))
    avg_qty_val = tl.load(avg_qty_ptr + idx_safe, mask=found & mask, other=0.0)
    
    # Compute threshold and filter
    threshold = 0.2 * avg_qty_val
    keep = found & (qty < threshold)
    
    # Atomic add sum of prices for kept rows
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price, 0.0)))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_q17_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q17_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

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
    
    Description: TPC-H Q17 with Triton fusion. cuDF filters part table by brand/container,
    then PyTorch computes per-part average quantities via scatter_add operations on GPU.
    A single fused Triton kernel performs: binary search for matching partkeys, loads
    the per-part average quantity, evaluates l_quantity < 0.2 * avg_qty, and atomically
    sums qualifying extended prices - all in one pass over the lineitem table.
    
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]
    
    # cuDF: Filter part table (small - typically < 100k rows after filters)
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]
    
    # Convert filtered part keys and all lineitem columns to GPU tensors
    part_keys = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    
    # Sort part_keys for binary search in kernel
    part_keys_sorted, _ = torch.sort(part_keys)
    n_parts = part_keys_sorted.numel()
    
    # Compute per-part average quantity using PyTorch scatter operations
    # This computes avg(l_quantity) for each partkey in parallel on GPU
    idx = torch.searchsorted(part_keys_sorted, l_partkey)
    idx = torch.clamp(idx, max=n_parts - 1)
    found = part_keys_sorted[idx] == l_partkey
    
    # Only process matching lineitems
    sel_idx = idx[found]
    sel_qty = l_quantity[found]
    
    # Atomic scatter-add to compute sums and counts
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=l_partkey.device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=l_partkey.device)
    
    sum_qty.scatter_add_(0, sel_idx, sel_qty)
    cnt_qty.scatter_add_(0, sel_idx, torch.ones_like(sel_qty))
    
    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    
    # Single Triton kernel: fuse the remaining filter and aggregation
    n = l_partkey.numel()
    out = torch.zeros(1, dtype=torch.float64, device=l_partkey.device)
    
    BLOCK_SIZE = 4096
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _K._q17_fused_kernel[grid](
        l_partkey, l_quantity, l_extendedprice,
        part_keys_sorted, avg_qty,
        n_parts, out, n,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return float(out.item() / 7.0)
