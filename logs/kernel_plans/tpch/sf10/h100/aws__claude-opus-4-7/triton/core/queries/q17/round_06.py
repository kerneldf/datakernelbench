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


@triton.jit
def _q17_avg_kernel(
    partkey_ptr, quantity_ptr,
    sorted_keys_ptr,
    sum_ptr, cnt_ptr,
    n_elements, n_parts,
    BLOCK_SIZE: tl.constexpr,
    LOG2_NP: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)

    # Binary search (lower_bound) on sorted_keys, fixed iterations = LOG2_NP+1.
    lo = tl.zeros(pk.shape, dtype=tl.int32)
    hi = tl.full(pk.shape, n_parts, dtype=tl.int32)
    for _ in tl.static_range(0, LOG2_NP + 1):
        mid = (lo + hi) >> 1
        # mid in [0, n_parts) by construction once n_parts>0
        kv = tl.load(sorted_keys_ptr + mid, mask=mask, other=0)
        cond = kv < pk
        lo = tl.where(cond, mid + 1, lo)
        hi = tl.where(cond, hi, mid)

    idx = lo
    in_range = mask & (idx < n_parts)
    idx_safe = tl.where(in_range, idx, 0)
    found_key = tl.load(sorted_keys_ptr + idx_safe, mask=in_range, other=-1)
    keep = in_range & (found_key == pk)

    qty = tl.load(quantity_ptr + offs, mask=keep, other=0.0)
    tl.atomic_add(sum_ptr + idx_safe, qty, mask=keep)
    tl.atomic_add(cnt_ptr + idx_safe, tl.where(keep, 1.0, 0.0), mask=keep)


@triton.jit
def _q17_sum_kernel(
    partkey_ptr, quantity_ptr, price_ptr,
    sorted_keys_ptr, threshold_ptr,
    out_ptr,
    n_elements, n_parts,
    BLOCK_SIZE: tl.constexpr,
    LOG2_NP: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)

    lo = tl.zeros(pk.shape, dtype=tl.int32)
    hi = tl.full(pk.shape, n_parts, dtype=tl.int32)
    for _ in tl.static_range(0, LOG2_NP + 1):
        mid = (lo + hi) >> 1
        kv = tl.load(sorted_keys_ptr + mid, mask=mask, other=0)
        cond = kv < pk
        lo = tl.where(cond, mid + 1, lo)
        hi = tl.where(cond, hi, mid)

    idx = lo
    in_range = mask & (idx < n_parts)
    idx_safe = tl.where(in_range, idx, 0)
    found_key = tl.load(sorted_keys_ptr + idx_safe, mask=in_range, other=-1)
    in_part = in_range & (found_key == pk)

    thr = tl.load(threshold_ptr + idx_safe, mask=in_part, other=0.0)
    qty = tl.load(quantity_ptr + offs, mask=in_part, other=0.0)
    keep = in_part & (qty < thr)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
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


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Triton fused TPC-H Q17:
      - sort filtered part keys (small, ~few thousand) once.
      - Pass 1 kernel: per-row binary search membership; scatter-add quantity.
      - Pass 2 kernel: same search; compare qty < 0.2*avg; atomic-add price.
    Sorted keys (~tens of KB) fit in L2; binary search is fast and avoids
    materializing temporaries (sel_idx, sel_qty, sel_price) used by reference.
    Two passes touch lineitem twice but each pass is a single fused HBM scan.
    """
    device = l_partkey.device
    n = int(l_partkey.numel())
    n_parts = int(part_keys.numel())

    if n == 0 or n_parts == 0:
        return torch.zeros((), dtype=torch.float64, device=device)

    # Cast to int32 sorted keys table — smaller HBM/L2 footprint, still safe
    # because partkey range is < 2^31 for SF<=1000.
    sorted_keys64, _ = torch.sort(part_keys)
    # Keep int64 for direct compare with l_partkey (avoids widening per-row).
    sorted_keys = sorted_keys64.contiguous()

    log2_np = max(0, (n_parts - 1).bit_length())  # ceil(log2(n_parts))

    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)

    BLOCK = 2048
    grid = (triton.cdiv(n, BLOCK),)

    _K._q17_avg_kernel[grid](
        l_partkey, l_quantity,
        sorted_keys,
        sum_qty, cnt_qty,
        n, n_parts,
        BLOCK_SIZE=BLOCK, LOG2_NP=log2_np,
        num_warps=8, num_stages=3,
    )

    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    threshold = 0.2 * avg_qty

    out = torch.zeros(1, dtype=torch.float64, device=device)
    _K._q17_sum_kernel[grid](
        l_partkey, l_quantity, l_extendedprice,
        sorted_keys, threshold,
        out,
        n, n_parts,
        BLOCK_SIZE=BLOCK, LOG2_NP=log2_np,
        num_warps=8, num_stages=3,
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

    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    res = _query_core(l_partkey_t, l_quantity_t, l_extendedprice_t, part_keys_t)
    return float(res.item())
