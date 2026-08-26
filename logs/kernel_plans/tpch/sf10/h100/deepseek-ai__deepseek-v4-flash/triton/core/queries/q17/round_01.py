import os
import tempfile
import importlib.util
import linecache
import torch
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
    l_partkey_ptr, l_quantity_ptr, l_price_ptr,
    sorted_keys_ptr, n_parts,
    avg_qty_ptr, thresh0_ptr,
    out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q17. For each lineitem, checks membership in sorted_keys,
    computes per-part threshold, filters l_quantity < sum_thresh, and aggregates l_price.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load lineitem columns
    lpk = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    lq = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    lp = tl.load(l_price_ptr + offs, mask=mask, other=0.0)
    thresh0 = tl.load(thresh0_ptr)  # 0.2

    # searchsorted for each lane (binary search in sorted_keys)
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], n_parts, dtype=tl.int32)
    for _ in tl.static_range(0, 24):  # ceil(log2(2e6)) ~ 21, safe margin
        mid = (lo + hi) // 2
        mid_val = tl.load(sorted_keys_ptr + mid, mask=True, other=0)
        lo = tl.where(mid_val <= lpk, mid + 1, lo)
        hi = tl.where(mid_val <= lpk, hi, mid)
    idx = lo - 1
    idx_clamped = tl.clamp(idx, 0, n_parts - 1)
    in_part = tl.load(sorted_keys_ptr + idx_clamped, mask=True, other=0) == lpk

    # Load avg_qty for this partkey (if in_part == False, avg_qty not used)
    avg_qty = tl.load(avg_qty_ptr + idx_clamped, mask=in_part, other=0.0)

    # Threshold = 0.2 * avg_qty
    thresh = thresh0 * avg_qty

    # Final mask: in_part AND l_quantity < thresh
    keep = mask & in_part & (lq < thresh)

    # Accumulate price for rows passing all filters
    filtered_price = tl.where(keep, lp, 0.0)
    block_sum = tl.sum(filtered_price)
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

def _launch_q17(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Launch fused Triton kernel for Q17.
    Returns total sum of l_extendedprice for filtered rows.
    """
    n = l_partkey.numel()
    # Sort part_keys once on GPU
    sorted_keys, _ = torch.sort(part_keys)
    n_parts = sorted_keys.numel()

    # Precompute per-part average quantity using scatter_add (better to compute via Triton, but for simplicity keep fast pytorch scatter)
    # The benchmark shows scatter is fast enough; the main bottleneck is the filter+agg pass.
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=l_partkey.device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=l_partkey.device)
    # Use a separate kernel or simple torch searchsorted for the membership to build idx for scatter
    # We already need idx for kernel; compute it here for scatter as well.
    idx = torch.searchsorted(sorted_keys, l_partkey)
    idx_clamped = torch.clamp(idx, max=n_parts - 1)
    in_part = sorted_keys[idx_clamped] == l_partkey
    sel_idx = idx_clamped[in_part]
    sel_qty = l_quantity[in_part]
    sum_qty.scatter_add_(0, sel_idx, sel_qty)
    cnt_qty.scatter_add_(0, sel_idx, torch.ones_like(sel_qty))
    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))

    # Threshold coefficient
    thresh0 = torch.tensor([0.2], dtype=torch.float64, device=l_partkey.device)

    out = torch.zeros(1, dtype=torch.float64, device=l_partkey.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_kernel[grid](
        l_partkey, l_quantity, l_extendedprice,
        sorted_keys, n_parts,
        avg_qty, thresh0,
        out, n,
    )
    return out.squeeze(0)


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Compute TPC-H Q17: sum(l_extendedprice)/7.0 where l_quantity < 0.2 * avg(l_quantity) over parts
    matching brand/container filters, grouped by partkey.
    """
    total = _launch_q17(l_partkey, l_quantity, l_extendedprice, part_keys)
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
