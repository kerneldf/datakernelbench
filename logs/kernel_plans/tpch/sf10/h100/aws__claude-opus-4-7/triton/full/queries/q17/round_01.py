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

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements", "n_parts"],
    reset_to_zero=["sum_ptr", "cnt_ptr"],
)
@triton.jit
def _q17_avg_kernel(
    l_partkey_ptr,        # int64 [n_elements]
    l_quantity_ptr,       # fp64  [n_elements]
    sorted_keys_ptr,      # int64 [n_parts]
    sum_ptr,              # fp64  [n_parts]
    cnt_ptr,              # fp64  [n_parts]
    idx_out_ptr,          # int32 [n_elements] - membership idx (-1 if not member)
    n_elements,
    n_parts,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    key = tl.load(l_partkey_ptr + offs, mask=mask, other=0).to(tl.int64)

    # binary search in sorted_keys for each lane
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], n_parts, dtype=tl.int32)
    # iterate enough times to cover up to ~2M parts (log2(2e6) ~ 21)
    for _ in tl.static_range(0, 24):
        mid = (lo + hi) // 2
        mid_safe = tl.minimum(mid, n_parts - 1)
        midkey = tl.load(sorted_keys_ptr + mid_safe, mask=(mid < n_parts), other=0).to(tl.int64)
        lt = midkey < key
        lo = tl.where(lt, mid + 1, lo)
        hi = tl.where(lt, hi, mid)
    # lo is lower_bound
    idx_clamped = tl.minimum(lo, n_parts - 1)
    found_key = tl.load(sorted_keys_ptr + idx_clamped, mask=mask, other=-1).to(tl.int64)
    is_member = mask & (found_key == key) & (lo < n_parts)

    idx_out = tl.where(is_member, idx_clamped, -1)
    tl.store(idx_out_ptr + offs, idx_out, mask=mask)

    # scatter-add quantity and count for member rows
    qty = tl.load(l_quantity_ptr + offs, mask=is_member, other=0.0)
    # atomic_add with mask
    tl.atomic_add(sum_ptr + idx_clamped, qty, mask=is_member)
    tl.atomic_add(cnt_ptr + idx_clamped, tl.where(is_member, 1.0, 0.0), mask=is_member)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q17_sum_kernel(
    idx_ptr,              # int32 [n_elements]
    l_quantity_ptr,       # fp64  [n_elements]
    l_extendedprice_ptr,  # fp64  [n_elements]
    threshold_ptr,        # fp64  [n_parts]  (= 0.2 * avg_qty per part, 0 if cnt==0)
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
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price, 0.0)))


@triton.jit
def _q17_threshold_kernel(
    sum_ptr, cnt_ptr, thresh_ptr, n_parts,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_parts
    s = tl.load(sum_ptr + offs, mask=mask, other=0.0)
    c = tl.load(cnt_ptr + offs, mask=mask, other=0.0)
    avg = tl.where(c > 0, s / c, 0.0)
    tl.store(thresh_ptr + offs, 0.2 * avg, mask=mask)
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
    Description:
        TPC-H Q17 — fused Triton implementation. cuDF performs the small string
        filter on `part` (brand/container). Two fused Triton passes over lineitem
        run on GPU:
          1) For each lineitem row, binary-search the sorted filtered partkeys
             to determine membership and (if member) atomically accumulate the
             per-part quantity sum/count into dense per-part buffers. Membership
             index is materialised once into an int32 vector to avoid a second
             search.
          2) Compute per-part thresholds (0.2 * avg) into a small dense vector,
             then re-scan lineitem (using the cached membership index) and
             atomic-sum extendedprice for rows below threshold.
        This replaces the eager torch.searchsorted + scatter_add + gather path
        with two fused memory-bound passes.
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

    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    idx_buf = torch.empty(n_elements, dtype=torch.int32, device=device)

    grid_le = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q17_avg_kernel[grid_le](
        l_partkey, l_quantity, sorted_keys,
        sum_qty, cnt_qty, idx_buf,
        n_elements, n_parts,
    )

    thresh = torch.empty(n_parts, dtype=torch.float64, device=device)
    grid_p = lambda meta: (triton.cdiv(n_parts, meta["BLOCK_SIZE"]),)
    _K._q17_threshold_kernel[grid_p](
        sum_qty, cnt_qty, thresh, n_parts, BLOCK_SIZE=1024,
    )

    out = torch.zeros(1, dtype=torch.float64, device=device)
    _K._q17_sum_kernel[grid_le](
        idx_buf, l_quantity, l_extendedprice, thresh, out, n_elements,
    )

    return float(out.item()) / 7.0
