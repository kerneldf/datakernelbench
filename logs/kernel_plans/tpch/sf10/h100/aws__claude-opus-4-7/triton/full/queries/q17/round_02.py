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
    l_partkey_ptr,        # int64 [n_elements]
    l_quantity_ptr,       # fp64  [n_elements]
    sorted_keys_ptr,      # int64 [n_parts]
    sum_ptr,              # fp64  [n_parts]
    cnt_ptr,              # int32 [n_parts]
    idx_out_ptr,          # int32 [n_elements] (-1 if not member)
    n_elements,
    n_parts,
    LOG2_PARTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    key = tl.load(l_partkey_ptr + offs, mask=mask, other=0)

    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], n_parts, dtype=tl.int32)
    for _ in tl.static_range(0, LOG2_PARTS):
        mid = (lo + hi) >> 1
        mid_safe = tl.minimum(mid, n_parts - 1)
        midkey = tl.load(sorted_keys_ptr + mid_safe)
        lt = midkey < key
        lo = tl.where(lt, mid + 1, lo)
        hi = tl.where(lt, hi, mid)

    idx_clamped = tl.minimum(lo, n_parts - 1)
    found_key = tl.load(sorted_keys_ptr + idx_clamped, mask=mask, other=-1)
    is_member = mask & (found_key == key) & (lo < n_parts)

    idx_out = tl.where(is_member, idx_clamped, -1)
    tl.store(idx_out_ptr + offs, idx_out, mask=mask)

    qty = tl.load(l_quantity_ptr + offs, mask=is_member, other=0.0)
    tl.atomic_add(sum_ptr + idx_clamped, qty, mask=is_member)
    tl.atomic_add(cnt_ptr + idx_clamped, tl.where(is_member, 1, 0), mask=is_member)


@triton.jit
def _q17_threshold_kernel(
    sum_ptr, cnt_ptr, thresh_ptr, n_parts,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_parts
    s = tl.load(sum_ptr + offs, mask=mask, other=0.0)
    c = tl.load(cnt_ptr + offs, mask=mask, other=0).to(tl.float64)
    avg = tl.where(c > 0, s / c, 0.0)
    tl.store(thresh_ptr + offs, 0.2 * avg, mask=mask)


@triton.jit
def _q17_sum_kernel(
    idx_ptr,              # int32 [n_elements]
    l_quantity_ptr,       # fp64  [n_elements]
    l_extendedprice_ptr,  # fp64  [n_elements]
    threshold_ptr,        # fp64  [n_parts]
    out_ptr,              # fp64  [1]
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    idx = tl.load(idx_ptr + offs, mask=mask, other=-1)
    is_member = mask & (idx >= 0)
    idx_safe = tl.where(is_member, idx, 0)

    thresh = tl.load(threshold_ptr + idx_safe, mask=is_member, other=0.0)
    qty = tl.load(l_quantity_ptr + offs, mask=is_member, other=0.0)
    keep = is_member & (qty < thresh)

    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    block_sum = tl.sum(tl.where(keep, price, 0.0))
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
                            FROM lineitem WHERE l_partkey = p_partkey);
    Description:
        TPC-H Q17. cuDF filters `part` by brand/container (small strings).
        Two fused Triton passes over lineitem:
          (1) per-row binary search into sorted filtered partkeys; on hit,
              atomic-add quantity into dense per-part sum + count buffers and
              cache membership idx in int32 to avoid a second search.
          (2) re-scan lineitem with cached idx, look up 0.2*avg threshold,
              atomic-sum extendedprice where qty < thresh.
        Two memory-bound passes replace torch.searchsorted + scatter_add +
        gather + boolean masking from the eager reference.
    Params:
        brand_val (str): brand filter literal for p_brand.
        container_val (str): container filter literal for p_container.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    part_mask = (df_part["p_brand"] == brand_val) & (df_part["p_container"] == container_val)
    df_part_f = df_part[part_mask]

    part_keys_t = torch.as_tensor(df_part_f["p_partkey"].to_cupy(), dtype=torch.int64)
    sorted_keys, _ = torch.sort(part_keys_t)
    n_parts = int(sorted_keys.numel())

    l_partkey = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)

    n_elements = int(l_partkey.numel())
    device = l_partkey.device

    if n_parts == 0 or n_elements == 0:
        return 0.0

    # ceil(log2(n_parts))
    log2_parts = 1
    v = n_parts - 1
    while v > 0:
        v >>= 1
        log2_parts += 1
    log2_parts = max(log2_parts, 1)

    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.int32, device=device)
    idx_buf = torch.empty(n_elements, dtype=torch.int32, device=device)

    BLOCK = 1024
    grid_le = (triton.cdiv(n_elements, BLOCK),)
    _K._q17_avg_kernel[grid_le](
        l_partkey, l_quantity, sorted_keys,
        sum_qty, cnt_qty, idx_buf,
        n_elements, n_parts,
        LOG2_PARTS=log2_parts,
        BLOCK_SIZE=BLOCK,
        num_warps=4,
        num_stages=2,
    )

    thresh = torch.empty(n_parts, dtype=torch.float64, device=device)
    BLOCK_P = 256
    grid_p = (triton.cdiv(n_parts, BLOCK_P),)
    _K._q17_threshold_kernel[grid_p](
        sum_qty, cnt_qty, thresh, n_parts, BLOCK_SIZE=BLOCK_P,
        num_warps=4, num_stages=2,
    )

    out = torch.zeros(1, dtype=torch.float64, device=device)
    BLOCK2 = 4096
    grid_le2 = (triton.cdiv(n_elements, BLOCK2),)
    _K._q17_sum_kernel[grid_le2](
        idx_buf, l_quantity, l_extendedprice, thresh, out, n_elements,
        BLOCK_SIZE=BLOCK2,
        num_warps=8,
        num_stages=2,
    )

    return float(out.item()) / 7.0
