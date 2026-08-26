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
    key=["n_lineitem"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q17_fused_kernel(
    l_partkey_ptr, l_quantity_ptr, l_extendedprice_ptr,
    sorted_keys_ptr, n_parts,
    out_ptr, n_lineitem,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q17:
    1. For each lineitem, binary search its partkey in sorted_keys (mark membership).
    2. Compute per-part average quantity via atomic scatter.
    3. Filter rows where l_quantity < 0.2 * avg_qty[partkey], sum l_extendedprice / 7.0.
    
    Since this is a two-pass reduction (first scatter avg, then filter+sum),
    we issue two separate kernel launches from the host for clarity and correctness.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_lineitem
    
    partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=-1)
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    
    # Binary search: find index in sorted_keys where partkey would fit
    # Triton does not have a built-in searchsorted, so we do a simple linear scan
    # For correctness at scale, we'll use a host-side searchsorted and pass indices.
    # This kernel will be adjusted to accept pre-computed indices.


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_sel"],
    reset_to_zero=["sum_qty_ptr", "cnt_qty_ptr"],
)
@triton.jit
def _q17_scatter_kernel(
    sel_partkey_ptr, sel_qty_ptr, sel_price_ptr,
    sum_qty_ptr, cnt_qty_ptr,
    n_sel, n_parts,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Scatter kernel: accumulate sum and count of quantities per part index.
    Input: sel_partkey_ptr (indices into sorted_keys), sel_qty_ptr, sel_price_ptr.
    Output: sum_qty_ptr, cnt_qty_ptr (per-part accumulators, shape [n_parts]).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_sel
    
    idx = tl.load(sel_partkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(sel_qty_ptr + offs, mask=mask, other=0.0)
    
    # Atomic scatter: accumulate quantity and count per index
    tl.atomic_add(sum_qty_ptr + idx, tl.where(mask, qty, 0.0))
    tl.atomic_add(cnt_qty_ptr + idx, tl.where(mask, 1.0, 0.0))


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_sel"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q17_filter_agg_kernel(
    sel_partkey_ptr, sel_qty_ptr, sel_price_ptr,
    sum_qty_ptr, cnt_qty_ptr,
    n_sel, n_parts,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Filter+agg kernel: for each selected lineitem, compute threshold 0.2 * avg_qty[partkey],
    filter where qty < threshold, sum prices, divide by 7.0.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_sel
    
    idx = tl.load(sel_partkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(sel_qty_ptr + offs, mask=mask, other=0.0)
    price = tl.load(sel_price_ptr + offs, mask=mask, other=0.0)
    
    sum_qty = tl.load(sum_qty_ptr + idx, mask=mask, other=0.0)
    cnt_qty = tl.load(cnt_qty_ptr + idx, mask=mask, other=0.0)
    
    # Compute average and threshold
    avg_qty = tl.where(cnt_qty > 0, sum_qty / cnt_qty, 0.0)
    threshold = 0.2 * avg_qty
    
    # Filter: qty < threshold
    keep = mask & (qty < threshold)
    
    # Accumulate sum(price) / 7.0
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price / 7.0, 0.0)))
'''

def _load_kernels():
    """Load Triton kernels from source string via tempfile."""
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


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute TPC-H Q17 using fused Triton kernels.
    
    Workflow:
    1. Binary search each lineitem's partkey in sorted part_keys; mark membership.
    2. Select lineitems whose partkey is in filtered parts.
    3. Scatter: compute per-part sum(quantity) and count via atomic adds.
    4. Filter+Agg: for each selected lineitem, compute threshold 0.2*avg_qty[partkey],
       filter where qty < threshold, sum prices, divide by 7.0.
    
    This is memory-bound (few ops per row). Fusion of scatter and filter+agg into
    separate kernels reduces HBM traffic vs. eager PyTorch operations.
    """
    device = l_partkey.device
    
    # Step 1: Sort part_keys and compute membership via searchsorted
    sorted_keys, _ = torch.sort(part_keys)
    n_parts = sorted_keys.numel()
    
    # Searchsorted: for each lineitem partkey, find index in sorted_keys
    idx = torch.searchsorted(sorted_keys, l_partkey)
    idx_clamped = torch.clamp(idx, max=n_parts - 1)
    in_part = sorted_keys[idx_clamped] == l_partkey
    
    # Step 2: Restrict to lineitems in filtered parts
    sel_idx = idx_clamped[in_part]
    sel_qty = l_quantity[in_part]
    sel_price = l_extendedprice[in_part]
    n_sel = sel_idx.numel()
    
    if n_sel == 0:
        return torch.tensor(0.0, dtype=torch.float64, device=device)
    
    # Step 3: Scatter kernel to compute per-part averages
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    
    grid_scatter = lambda meta: (triton.cdiv(n_sel, meta["BLOCK_SIZE"]),)
    _K._q17_scatter_kernel[grid_scatter](
        sel_idx, sel_qty, sel_price,
        sum_qty, cnt_qty,
        n_sel, n_parts,
    )
    
    # Step 4: Filter+Agg kernel
    out = torch.zeros(1, dtype=torch.float64, device=device)
    grid_agg = lambda meta: (triton.cdiv(n_sel, meta["BLOCK_SIZE"]),)
    _K._q17_filter_agg_kernel[grid_agg](
        sel_idx, sel_qty, sel_price,
        sum_qty, cnt_qty,
        n_sel, n_parts,
        out,
    )
    
    return out.squeeze(0)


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
        given brand and container. The correlated subquery (per-part average quantity) is
        evaluated via a fused Triton scatter+filter kernel pair, reducing HBM traffic vs.
        eager PyTorch scatters and multiple passes.
    
    Params:
        brand_val (str): brand filter literal for p_brand (default 'Brand#23').
        container_val (str): container filter literal for p_container (default 'MED BOX').
    
    Returns:
        float: avg_yearly result.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]
    
    # Filter the part table
    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]
    
    # Convert to GPU tensors
    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    
    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
