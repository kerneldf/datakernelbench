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
def _q17_kernel(
    l_partkey_ptr, l_quantity_ptr, l_extendedprice_ptr,
    part_keys_ptr, avg_qty_ptr,
    n_parts, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load partkey and clamp to valid range
    l_partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=-1)
    
    # Binary search part_keys to find index - we'll use a simple approach:
    # Since part_keys is sorted, we check membership and get index
    # We'll iterate over a small fixed number of candidates per row
    # For efficiency, we'll use a hash-like approach with tl.searchsorted equivalent
    
    # Simpler: for each row, load part_keys pointer and compare
    # Since part_keys can be large, we'll use a more efficient approach:
    # Use vectorized search via tl.searchsorted in stages
    
    # For this kernel, we'll use the fact that part_keys is sorted.
    # We compute index via binary search manually.
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], n_parts, dtype=tl.int64)
    
    # Unrolled binary search iterations (log2(2M) ~ 21 iterations)
    # We'll unroll enough for typical case
    for _ in tl.static_range(0, 21):
        mid = (lo + hi) // 2
        mid_val = tl.load(part_keys_ptr + mid, mask=mid < n_parts, other=0)
        lo = tl.where(mid_val <= l_partkey, mid, lo)
        hi = tl.where(mid_val <= l_partkey, hi, mid)
    
    # After binary search, idx = hi or lo
    idx = hi
    idx = tl.clamp(idx, 0, n_parts - 1)
    found = tl.load(part_keys_ptr + idx, mask=idx < n_parts, other=-1) == l_partkey
    idx = tl.where(found, idx, tl.full([BLOCK_SIZE], -1, dtype=tl.int64))
    
    # Load quantity and price conditionally based on found
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    
    # Load average quantity for this partkey
    # Use mask to avoid OOB
    idx_safe = tl.where(found, idx, tl.full([BLOCK_SIZE], 0, dtype=tl.int64))
    avg_qty_val = tl.load(avg_qty_ptr + idx_safe, mask=found & mask, other=0.0)
    
    # Compute threshold
    threshold = 0.2 * avg_qty_val
    
    # Keep rows where quantity < threshold and partkey found
    keep = found & (qty < threshold)
    
    # Sum extendedprice for kept rows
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

def _compute_avg_qty_per_part(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute average l_quantity per partkey using scatter operations on GPU.
    This is a one-pass computation followed by division.
    
    Args:
        l_partkey: Tensor of lineitem partkeys (int64)
        l_quantity: Tensor of lineitem quantities (float64)
        part_keys: Sorted tensor of filtered partkeys (int64)
    
    Returns:
        avg_qty: Tensor of average quantity per partkey (float64)
    """
    n_parts = part_keys.numel()
    device = l_partkey.device
    
    # Find indices of matching partkeys
    idx = torch.searchsorted(part_keys, l_partkey)
    idx = torch.clamp(idx, max=n_parts - 1)
    found = part_keys[idx] == l_partkey
    
    # Only process matching rows
    sel_idx = idx[found]
    sel_qty = l_quantity[found]
    
    # Scatter add to compute sums and counts
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    
    # Use triton kernels for scatter add if large, but torch is fine here
    sum_qty.scatter_add_(0, sel_idx, sel_qty)
    cnt_qty.scatter_add_(0, sel_idx, torch.ones_like(sel_qty))
    
    # Compute average
    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    
    return avg_qty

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
    
    Description: TPC-H Q17 implementation using Triton fusion for the hot path.
    The pipeline works as follows:
    1. cuDF: Filter the part table (brand/container), extract partkeys.
    2. cuDF: Extract lineitem columns (partkey, quantity, price) as tensors.
    3. GPU (PyTorch): Compute per-part average quantity via scatter operations.
    4. GPU (Triton): Fused kernel loads partkeys, performs binary search against sorted
       part_keys to find matching rows, loads avg_qty for those parts, evaluates 
       l_quantity < 0.2 * avg_qty, and atomically sums conditional l_extendedprice.
       This single kernel replaces: join filter, threshold comparison, and aggregation,
       reducing memory traffic by only loading each row once.
    
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]
    
    # cuDF: Filter part table (small dimension)
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]
    
    # Convert to GPU tensors (cuDF → Cupy → Torch)
    part_keys = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    
    # Sort part_keys for binary search
    part_keys_sorted, _ = torch.sort(part_keys)
    n_parts = part_keys_sorted.numel()
    
    # Compute average quantity per part (GPU scatter operations)
    avg_qty = _compute_avg_qty_per_part(l_partkey, l_quantity, part_keys_sorted)
    
    # Triton fused kernel: filter + aggregate in one pass
    n = l_partkey.numel()
    out = torch.zeros(1, dtype=torch.float64, device=l_partkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_kernel[grid](
        l_partkey, l_quantity, l_extendedprice,
        part_keys_sorted, avg_qty,
        n_parts, out, n,
    )
    
    # Divide by 7.0 as per query specification
    return float(out.item() / 7.0)
