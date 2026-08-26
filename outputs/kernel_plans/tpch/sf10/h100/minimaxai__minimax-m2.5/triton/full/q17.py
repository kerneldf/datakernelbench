import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# Triton kernel for Q17: compute avg, threshold check, and sum extendedprice
# This is the hot path - fused filter+aggregate after group stats are ready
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
def _q17_final_kernel(
    l_quantity_ptr, l_price_ptr, indices_ptr,
    sum_qty_ptr, cnt_qty_ptr,
    out_ptr, n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load data
    l_qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    l_price = tl.load(l_price_ptr + offs, mask=mask, other=0.0)
    idx = tl.load(indices_ptr + offs, mask=mask, other=0)

    # Load sum and count for this partkey (use index 0 for safety)
    part_sum = tl.load(sum_qty_ptr + idx)
    part_cnt = tl.load(cnt_qty_ptr + idx)

    # Compute average and threshold: avg = sum/cnt, threshold = 0.2 * avg
    avg_qty = tl.where(part_cnt > 0, part_sum / part_cnt, 0.0)
    threshold = 0.2 * avg_qty

    # Keep if quantity < threshold
    keep = l_qty < threshold

    # Use tl.where to zero out non-kept values
    price_to_add = tl.where(keep, l_price, 0.0)

    # Sum and atomic add to output
    # Use reduction within block then atomic add
    block_sum = tl.sum(price_to_add, axis=0)
    tl.atomic_add(out_ptr, block_sum)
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
    Description: TPC-H Q17. Uses cuDF for part filtering, PyTorch scatter_add for 
        per-part quantity sums/counts, and a fused Triton kernel for threshold 
        filtering and final price aggregation. This combines cuDF string filtering 
        with efficient GPU tensor operations.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # cuDF: filter part table by brand and container
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    # Get sorted filtered part keys
    part_keys = df_part_f["p_partkey"].values
    sorted_keys = torch.as_tensor(part_keys, dtype=torch.int64)
    sorted_keys, _ = torch.sort(sorted_keys)
    n_parts = sorted_keys.numel()

    # GPU tensors for lineitem
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    n_elements = l_partkey_t.numel()
    device = l_partkey_t.device

    # Compute indices using searchsorted
    indices = torch.searchsorted(sorted_keys, l_partkey_t)
    indices_clamped = torch.clamp(indices, max=n_parts - 1)
    
    # Create mask for valid rows (partkey is in filtered parts)
    valid_mask = (sorted_keys[indices_clamped] == l_partkey_t)

    # Use PyTorch scatter_add for per-part sum/count (very efficient on GPU)
    # First, clamp indices to valid range
    valid_indices = torch.clamp(indices, 0, n_parts - 1)
    
    # Compute per-part quantity sums and counts
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    
    # Only scatter for valid rows
    sum_qty.scatter_add_(0, valid_indices[valid_mask], l_quantity_t[valid_mask])
    cnt_qty.scatter_add_(0, valid_indices[valid_mask], torch.ones_like(l_quantity_t[valid_mask]))

    # Compute average and threshold per part
    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    threshold = 0.2 * avg_qty

    # Apply threshold filter and sum price using fused Triton kernel
    # For each lineitem row, check if quantity < threshold[part_index]
    out = torch.zeros(1, dtype=torch.float64, device=device)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q17_final_kernel[grid](
        l_quantity_t, l_price_t, valid_indices,
        sum_qty, cnt_qty,
        out, n_elements,
    )

    return float(out.item()) / 7.0
