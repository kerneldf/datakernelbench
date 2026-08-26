import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# Triton kernels for Q17: compute per-part sums/counts and final aggregate
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# First pass: compute per-part sum of quantities and counts for valid indices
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
def _q17_pass1_kernel(
    l_quantity_ptr, indices_ptr, valid_ptr,
    n_parts,
    sum_qty_ptr, cnt_qty_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load quantity and pre-computed index
    l_qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    idx = tl.load(indices_ptr + offs, mask=mask, other=0)
    valid = tl.load(valid_ptr + offs, mask=mask, other=0)

    # Only process valid rows (where partkey was found in filtered parts)
    keep = (valid != 0) & (idx >= 0) & (idx < n_parts)

    # Use tl.where to select 0 or the actual value
    qty_to_add = tl.where(keep, l_qty, 0.0)
    cnt_to_add = tl.where(keep, 1.0, 0.0)

    # Atomic add - no mask, values are 0 for invalid rows
    for i in tl.static_range(BLOCK_SIZE):
        if mask:
            idx_val = idx
            tl.atomic_add(sum_qty_ptr + idx_val, qty_to_add)
            tl.atomic_add(cnt_qty_ptr + idx_val, cnt_to_add)


# Second pass: compute avg, threshold check, and sum extendedprice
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
def _q17_pass2_kernel(
    l_quantity_ptr, l_price_ptr, indices_ptr, valid_ptr,
    n_parts,
    sum_qty_ptr, cnt_qty_ptr,
    out_ptr, n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load quantity, price, and pre-computed index
    l_qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    l_price = tl.load(l_price_ptr + offs, mask=mask, other=0.0)
    idx = tl.load(indices_ptr + offs, mask=mask, other=0)
    valid = tl.load(valid_ptr + offs, mask=mask, other=0)

    # Check validity
    valid_row = (valid != 0) & (idx >= 0) & (idx < n_parts)

    # Load sum and count for this partkey (use index 0 for invalid rows)
    safe_idx = tl.where(valid_row, idx, 0)
    part_sum = tl.load(sum_qty_ptr + safe_idx)
    part_cnt = tl.load(cnt_qty_ptr + safe_idx)

    # Compute average and threshold: avg = sum/cnt, threshold = 0.2 * avg
    avg_qty = tl.where(part_cnt > 0, part_sum / part_cnt, 0.0)
    threshold = 0.2 * avg_qty

    # Keep if quantity < threshold (only for valid rows)
    final_keep = valid_row & (l_qty < threshold)

    # Use tl.where to select 0 or price
    price_to_add = tl.where(final_keep, l_price, 0.0)

    # Atomic add - no mask, values are 0 for invalid rows
    for i in tl.static_range(BLOCK_SIZE):
        if mask:
            tl.atomic_add(out_ptr, price_to_add)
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
    Description: TPC-H Q17. Uses cuDF to filter parts by brand/container, then
        pre-computes indices using torch.searchsorted, and runs two fused Triton
        passes: (1) compute per-part quantity sums/counts with atomics, 
        (2) compute avg, apply threshold filter, and accumulate price.
        This fuses filter+group-agg+filter+aggregate into minimal kernel launches.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # cuDF: filter part table by brand and container (small table)
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    # Extract filtered part keys and sort for binary search
    part_keys = df_part_f["p_partkey"].values
    sorted_keys = torch.as_tensor(part_keys, dtype=torch.int64)
    sorted_keys, _ = torch.sort(sorted_keys)
    n_parts = sorted_keys.numel()

    # Move lineitem columns to GPU tensors
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    n_elements = l_partkey_t.numel()
    device = l_partkey_t.device

    # Pre-compute indices using torch.searchsorted (vectorized on GPU)
    indices = torch.searchsorted(sorted_keys, l_partkey_t)
    indices_clamped = torch.clamp(indices, max=n_parts - 1)
    
    # Check which indices are valid (partkey actually matches)
    valid = (sorted_keys[indices_clamped] == l_partkey_t).to(torch.int32)

    # Allocate per-part accumulators
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)

    # --- Pass 1: compute per-part quantity sums and counts ---
    grid1 = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q17_pass1_kernel[grid1](
        l_quantity_t, indices, valid,
        n_parts,
        sum_qty, cnt_qty,
        n_elements,
    )

    # --- Pass 2: compute avg, filter by threshold, accumulate price ---
    out = torch.zeros(1, dtype=torch.float64, device=device)
    grid2 = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q17_pass2_kernel[grid2](
        l_quantity_t, l_price_t, indices, valid,
        n_parts,
        sum_qty, cnt_qty,
        out, n_elements,
    )

    return float(out.item()) / 7.0
