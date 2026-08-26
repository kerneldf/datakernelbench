import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# Triton kernels for Q17: fused filter+group-agg+filter+aggregate
# Using manual binary search since tl.searchsorted is not available
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _binary_search(keys_ptr, target, n_keys, lo: tl.constexpr, hi: tl.constexpr) -> tl.int32:
    # Binary search: find index of target in sorted keys
    # Returns hi (n_keys) if not found
    for _ in tl.static_range(lo, hi):
        mid = (lo + hi) // 2
        mid_val = tl.load(keys_ptr + mid)
        if mid_val < target:
            new_lo = mid + 1
        else:
            new_lo = lo
            new_hi = mid if mid_val >= target else hi
        lo = new_lo
        # Use a fixed-width type for hi to avoid Triton issues
        hi = new_hi if 'new_hi' in dir() else hi
    # Final check at lo
    found_idx = lo
    # Clamp to valid range
    valid = (found_idx < n_keys) & (tl.load(keys_ptr + found_idx) == target)
    return tl.where(valid, found_idx, n_keys)

# First pass: compute per-part sum of quantities and counts for filtered parts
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
    l_partkey_ptr, l_quantity_ptr,
    sorted_keys_ptr, n_parts,
    sum_qty_ptr, cnt_qty_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load partkey and quantity
    l_partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    l_qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)

    # Binary search manually for index
    # Use simple linear search for small n_parts, or implement binary search
    # Since n_parts is typically small (filtered parts), use linear search with early exit
    # n_parts comes from Python as int, convert to constexpr range
    n = n_parts
    idx = n  # default: not found

    # Linear search - n_parts is typically small (< 1000 for brand/container filter)
    # Use static loop with max iteration
    for i in tl.static_range(0, 256):
        if i < n:
            key = tl.load(sorted_keys_ptr + i)
            if key == l_partkey:
                idx = i
                break

    # Check validity: idx < n_parts
    valid = idx < n_parts

    # Accumulate using atomic_add for valid indices
    if mask and valid:
        tl.atomic_add(sum_qty_ptr + idx, l_qty)
        tl.atomic_add(cnt_qty_ptr + idx, 1.0)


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
    l_partkey_ptr, l_quantity_ptr, l_price_ptr,
    sorted_keys_ptr, n_parts,
    sum_qty_ptr, cnt_qty_ptr,
    out_ptr, n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load partkey, quantity, price
    l_partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    l_qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    l_price = tl.load(l_price_ptr + offs, mask=mask, other=0.0)

    # Binary search for index
    n = n_parts
    idx = n

    for i in tl.static_range(0, 256):
        if i < n:
            key = tl.load(sorted_keys_ptr + i)
            if key == l_partkey:
                idx = i
                break

    # Check validity
    valid = idx < n_parts

    # Load sum and count for this partkey
    part_sum = tl.load(sum_qty_ptr + idx)
    part_cnt = tl.load(cnt_qty_ptr + idx)

    # Compute average and threshold: avg = sum/cnt, threshold = 0.2 * avg
    avg_qty = tl.where(part_cnt > 0, part_sum / part_cnt, 0.0)
    threshold = 0.2 * avg_qty

    # Keep if quantity < threshold
    keep = valid & (l_qty < threshold)

    # Accumulate price for kept rows
    if mask and keep:
        tl.atomic_add(out_ptr, l_price)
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
        two fused Triton passes: (1) compute per-part quantity sums/counts with
        atomics, (2) compute avg, apply threshold filter, and accumulate price.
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
    sorted_keys, _ = torch.sort(torch.as_tensor(part_keys, dtype=torch.int64))
    n_parts = sorted_keys.numel()

    # Move lineitem columns to GPU tensors
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    n_elements = l_partkey_t.numel()
    device = l_partkey_t.device

    # Allocate per-part accumulators
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)

    # --- Pass 1: compute per-part quantity sums and counts ---
    grid1 = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q17_pass1_kernel[grid1](
        l_partkey_t, l_quantity_t,
        sorted_keys, n_parts,
        sum_qty, cnt_qty,
        n_elements,
    )

    # --- Pass 2: compute avg, filter by threshold, accumulate price ---
    out = torch.zeros(1, dtype=torch.float64, device=device)
    grid2 = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q17_pass2_kernel[grid2](
        l_partkey_t, l_quantity_t, l_price_t,
        sorted_keys, n_parts,
        sum_qty, cnt_qty,
        out, n_elements,
    )

    return float(out.item()) / 7.0
