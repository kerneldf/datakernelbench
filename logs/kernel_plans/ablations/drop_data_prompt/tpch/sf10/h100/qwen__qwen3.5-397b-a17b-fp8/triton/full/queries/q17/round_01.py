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
def _q17_fused_kernel(
    quantity_ptr,
    extendedprice_ptr,
    threshold_ptr,
    partkey_to_idx_ptr,
    valid_mask_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q17: filter lineitems by part membership and quantity threshold,
    then accumulate extendedprice sum in a single pass.
    
    Memory-bound optimization: one kernel launch instead of multiple torch operations,
    reducing HBM traffic by fusing filter + load + reduce.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load validity mask (1 if partkey matches filtered parts, 0 otherwise)
    valid = tl.load(valid_mask_ptr + offs, mask=mask, other=0).to(tl.int1)
    
    # Load partkey index (position in sorted partkeys / threshold array)
    partkey_idx = tl.load(partkey_to_idx_ptr + offs, mask=mask, other=0)
    
    # Load quantity for threshold comparison
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0)
    
    # Load threshold for this partkey (0.2 * avg_quantity for that part)
    threshold = tl.load(threshold_ptr + partkey_idx, mask=valid & mask, other=0.0)
    
    # Filter: valid partkey AND quantity < 0.2 * avg (i.e., quantity < threshold)
    keep = valid & (quantity < threshold)
    
    # Conditional load of extendedprice only for rows passing filter
    price = tl.load(extendedprice_ptr + offs, mask=keep & mask, other=0.0)
    
    # Atomic add to global sum (fp64 for precision)
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price, 0.0)))
'''


def _load_kernels():
    """
    Load Triton kernels from a temporary on-disk file.
    
    Required because @triton.jit kernels must be compiled from actual file paths,
    not from exec'd strings. This writes _KERNEL_SOURCE to a temp .py file and
    imports it via importlib.
    """
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q17_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Load kernels at module import time
_K = _load_kernels()


def _launch_q17_fused(
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    threshold: torch.Tensor,
    partkey_to_idx: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Launch the fused Triton kernel for Q17.
    
    GPU: Single fused kernel pass for filter + conditional load + reduce.
    This is memory-bound: we minimize HBM passes by doing everything in one launch.
    
    Args:
        l_quantity: Lineitem quantities (float64)
        l_extendedprice: Lineitem extended prices (float64)
        threshold: Per-part threshold = 0.2 * avg_quantity (float64)
        partkey_to_idx: Index mapping each lineitem to its part's position in threshold array
        valid_mask: Boolean mask (1/0) indicating if lineitem's partkey is in filtered parts
    
    Returns:
        Sum of extendedprice for filtered lineitems
    """
    n = l_quantity.numel()
    out = torch.zeros(1, dtype=torch.float64, device=l_quantity.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_fused_kernel[grid](
        l_quantity,
        l_extendedprice,
        threshold,
        partkey_to_idx,
        valid_mask,
        out,
        n,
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
    
    GPU Execution Plan (Triton fused):
    1. cuDF: Filter part table by brand/container (string ops, small table)
    2. Host (torch): Sort partkeys, compute partkey->index mapping via searchsorted
    3. Host (torch): Compute per-part avg quantity via scatter_add (grouped reduce)
    4. GPU (Triton): Fused kernel - filter by part membership + quantity threshold,
       conditional load of extendedprice, atomic sum reduction
    
    Why faster than reference:
    - Fuses filter + threshold check + price load + sum into ONE kernel launch
    - Reduces HBM traffic: no intermediate tensors for filtered subsets
    - Conditional load avoids reading extendedprice for non-matching rows
    - Autotuned BLOCK_SIZE/warps/stages for H100 memory bandwidth optimization
    
    Args:
        l_partkey: Lineitem partkeys (int64)
        l_quantity: Lineitem quantities (float64)
        l_extendedprice: Lineitem extended prices (float64)
        part_keys: Filtered partkeys from part table (int64)
    
    Returns:
        Sum of extendedprice / 7.0 (float64 scalar tensor)
    """
    # Sort partkeys for binary search (searchsorted requires sorted input)
    sorted_keys, _ = torch.sort(part_keys)
    n_parts = sorted_keys.numel()
    
    # Map each lineitem partkey to index in sorted partkeys
    idx = torch.searchsorted(sorted_keys, l_partkey)
    idx_clamped = torch.clamp(idx, max=n_parts - 1)
    
    # Validity mask: 1 if partkey exists in filtered parts, 0 otherwise
    valid_mask = (sorted_keys[idx_clamped] == l_partkey).to(torch.int32)
    
    # Compute per-part average quantity using scatter_add (grouped reduce on GPU)
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=l_quantity.device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=l_quantity.device)
    
    # Only scatter for valid lineitems (partkey in filtered parts)
    valid_lineitems = valid_mask.bool()
    valid_idx = idx_clamped[valid_lineitems]
    valid_qty = l_quantity[valid_lineitems]
    
    sum_qty.scatter_add_(0, valid_idx, valid_qty)
    cnt_qty.scatter_add_(0, valid_idx, torch.ones_like(valid_qty))
    
    # Compute threshold = 0.2 * avg_quantity per part
    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    threshold = (0.2 * avg_qty).to(torch.float64)
    
    # Launch fused Triton kernel: filter + conditional load + sum
    total = _launch_q17_fused(
        l_quantity,
        l_extendedprice,
        threshold,
        idx_clamped,
        valid_mask,
    )
    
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
    
    Description:
        TPC-H Q17: Computes the small-quantity order revenue average for parts of a
        given brand and container. Uses a correlated subquery pattern evaluated as
        a grouped average over all lineitems for each filtered partkey.
        
        Execution Plan (cuDF + Triton fused):
        - cuDF: Filter part table by brand/container (string comparisons, small table)
        - torch (host): Sort partkeys, compute index mapping via searchsorted
        - torch (host): Per-part scatter_add for quantity sum/count (grouped reduce)
        - Triton (GPU): Fused kernel for filter + threshold check + conditional load + sum
          * Single kernel launch minimizes kernel overhead
          * Conditional load reduces HBM traffic for non-matching rows
          * Autotuned block size/warps for H100 bandwidth optimization
        
        Why faster than reference:
        - Fuses multiple torch operations into one Triton kernel
        - Avoids creating intermediate filtered tensors
        - Memory-bound optimization: fewer HBM passes, better coalescing
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables with keys "lineitem" and "part"
        brand_val (str): Brand filter literal for p_brand (default: "Brand#23")
        container_val (str): Container filter literal for p_container (default: "MED BOX")
    
    Returns:
        float: The computed avg_yearly value (sum(l_extendedprice) / 7.0)
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]
    
    # Filter part table by brand and container (cuDF, string ops on small table)
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]
    
    # Convert to GPU tensors (float64 for aggregates and decimal columns)
    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    
    # Execute fused GPU pipeline
    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    
    return float(res.item())
