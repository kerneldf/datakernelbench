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
    key=["n_selected"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q17_final_kernel(
    quantity_ptr, price_ptr,
    part_idx_ptr,
    threshold_ptr,
    out_ptr,
    n_selected,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q17 final pass: threshold check + conditional price load + summation.
    
    Memory-bound optimization: loads quantity, part_idx, threshold, and price in one pass,
    applies the l_quantity < 0.2 * avg(l_quantity) filter in registers, and conditionally
    accumulates price. This reduces HBM traffic vs. separate filter + load + sum passes.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_selected
    
    # Load quantity and part index for selected lineitems (partkey matched filtered parts)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    part_idx = tl.load(part_idx_ptr + offs, mask=mask, other=0)
    
    # Load threshold for each part (threshold = 0.2 * avg_qty for that part)
    thresh = tl.load(threshold_ptr + part_idx, mask=mask, other=0.0)
    
    # Check if quantity < threshold (the correlated subquery condition)
    keep = quantity < thresh
    
    # Load price only for rows that pass the filter (conditional load saves bandwidth)
    price = tl.load(price_ptr + offs, mask=mask & keep, other=0.0)
    
    # Sum prices where keep is true and atomically accumulate to global output
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price, 0.0)))
'''


def _load_kernels():
    """
    Write Triton kernel source to temp file and import as module.
    Required pattern: Triton JIT kernels must be loaded from disk, not defined in exec'd module.
    """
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


def _launch_q17_final(
    quantity: torch.Tensor,
    price: torch.Tensor,
    part_idx: torch.Tensor,
    threshold: torch.Tensor,
) -> torch.Tensor:
    """
    Launch Triton kernel for final threshold filter + price summation.
    
    GPU: Triton fused kernel (one pass for filter + conditional load + sum).
    Returns: scalar tensor with summed price.
    """
    n_selected = quantity.numel()
    if n_selected == 0:
        return torch.zeros(1, dtype=torch.float64, device=quantity.device)
    
    out = torch.zeros(1, dtype=torch.float64, device=quantity.device)
    grid = lambda meta: (triton.cdiv(n_selected, meta["BLOCK_SIZE"]),)
    _K._q17_final_kernel[grid](
        quantity, price, part_idx, threshold, out, n_selected,
    )
    return out.squeeze(0)


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute TPC-H Q17: sum(l_extendedprice)/7.0 where l_quantity < 0.2 * avg(l_quantity)
    over parts matching brand/container filters, grouped by partkey.
    
    GPU execution:
    - cuDF: filters part table by brand/container (string comparisons).
    - PyTorch: builds partkey membership mapping via searchsorted, computes per-part
      averages via scatter_add (efficient grouped aggregation).
    - Triton: fuses final threshold check + conditional price load + summation in one
      kernel pass, reducing HBM traffic for the memory-bound lineitem scan.
    
    Returns: scalar tensor with avg_yearly = sum(price) / 7.0
    """
    # Build a dense mapping for filtered partkeys via searchsorted on sorted part_keys.
    sorted_keys, _ = torch.sort(part_keys)
    n_parts = sorted_keys.numel()
    
    if n_parts == 0:
        return torch.zeros(1, dtype=torch.float64, device=l_partkey.device)

    # For each lineitem row, find index in sorted_keys; mark membership.
    idx = torch.searchsorted(sorted_keys, l_partkey)
    idx_clamped = torch.clamp(idx, max=n_parts - 1)
    in_part = sorted_keys[idx_clamped] == l_partkey

    # Restrict to lineitems whose partkey is in the filtered parts
    sel_idx = idx_clamped[in_part]
    sel_qty = l_quantity[in_part]
    sel_price = l_extendedprice[in_part]

    # Compute per-part average quantity via scatter reductions (PyTorch optimized)
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=l_quantity.device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=l_quantity.device)
    sum_qty.scatter_add_(0, sel_idx, sel_qty)
    cnt_qty.scatter_add_(0, sel_idx, torch.ones_like(sel_qty, dtype=torch.float64))

    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    threshold = 0.2 * avg_qty

    # Use Triton kernel for final threshold filter + price summation (fused, memory-bound)
    total = _launch_q17_final(sel_qty, sel_price, sel_idx, threshold)
    return total / 7.0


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
        given brand and container. The correlated subquery is evaluated as a grouped average
        over all lineitems for each filtered partkey. Execution plan:
        - cuDF: filters part table by brand/container (string comparisons on CPU/GPU).
        - PyTorch: builds partkey membership mapping via searchsorted, computes per-part
          averages via scatter_add (efficient grouped aggregation on GPU tensors).
        - Triton: fuses the final threshold check + conditional price load + summation in
          one kernel pass, reducing HBM traffic for the memory-bound lineitem scan vs.
          multiple eager passes. This fusion is the primary speedup for this query.
    
    Params:
        brand_val (str): brand filter literal for p_brand (default: "Brand#23").
        container_val (str): container filter literal for p_container (default: "MED BOX").
    
    Returns:
        float: avg_yearly = sum(l_extendedprice for filtered lineitems) / 7.0
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # Filter the part table first (string comparisons in cuDF)
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    # Convert to GPU tensors (float64 for aggregates and decimal columns)
    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
