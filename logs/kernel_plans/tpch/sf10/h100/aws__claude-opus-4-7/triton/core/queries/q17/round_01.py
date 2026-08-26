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
    key=["n_elements"],
    reset_to_zero=["sum_ptr", "cnt_ptr"],
)
@triton.jit
def _q17_avg_kernel(
    partkey_ptr, quantity_ptr,
    sorted_keys_ptr, sum_ptr, cnt_ptr,
    n_elements, n_parts,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # Binary search for pk in sorted_keys
    lo = tl.zeros_like(pk)
    hi = tl.full(pk.shape, n_parts, dtype=pk.dtype)
    # log2(n_parts) iterations; n_parts <= 2_000_000 < 2^21, use 22 iters
    for _ in tl.static_range(0, 22):
        mid = (lo + hi) // 2
        mid_safe = tl.where(mid < n_parts, mid, 0)
        kv = tl.load(sorted_keys_ptr + mid_safe, mask=(mid < n_parts), other=0)
        lo = tl.where(kv < pk, mid + 1, lo)
        hi = tl.where(kv < pk, hi, mid)

    idx = lo
    idx_safe = tl.where(idx < n_parts, idx, 0)
    found_key = tl.load(sorted_keys_ptr + idx_safe, mask=(idx < n_parts) & mask, other=-1)
    keep = mask & (idx < n_parts) & (found_key == pk)

    # scatter add per-row to sum/cnt indexed by idx
    one = tl.where(keep, 1.0, 0.0)
    qty_kept = tl.where(keep, qty, 0.0)
    # Atomic adds; mask gates the address
    tl.atomic_add(sum_ptr + idx_safe, qty_kept, mask=keep)
    tl.atomic_add(cnt_ptr + idx_safe, one, mask=keep)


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
    partkey_ptr, quantity_ptr, price_ptr,
    sorted_keys_ptr, threshold_ptr, out_ptr,
    n_elements, n_parts,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    lo = tl.zeros_like(pk)
    hi = tl.full(pk.shape, n_parts, dtype=pk.dtype)
    for _ in tl.static_range(0, 22):
        mid = (lo + hi) // 2
        mid_safe = tl.where(mid < n_parts, mid, 0)
        kv = tl.load(sorted_keys_ptr + mid_safe, mask=(mid < n_parts), other=0)
        lo = tl.where(kv < pk, mid + 1, lo)
        hi = tl.where(kv < pk, hi, mid)

    idx = lo
    idx_safe = tl.where(idx < n_parts, idx, 0)
    found_key = tl.load(sorted_keys_ptr + idx_safe, mask=(idx < n_parts) & mask, other=-1)
    in_part = mask & (idx < n_parts) & (found_key == pk)

    thr = tl.load(threshold_ptr + idx_safe, mask=in_part, other=0.0)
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
    Triton fused implementation of TPC-H Q17 hot path.

    Two fused passes over lineitem:
      1) _q17_avg_kernel: per-row binary search into sorted filtered partkeys,
         scatter-add quantity sum and count per matched part.
      2) _q17_sum_kernel: same membership test, then compare l_quantity to
         0.2 * avg per part (precomputed on device), accumulate l_extendedprice.

    Faster than reference because:
      - Avoids materializing temporary masked tensors (sel_idx/sel_qty/sel_price).
      - Each row touches columns once per pass with coalesced loads.
      - Atomic adds operate only on filtered rows; threshold computed once.
    """
    device = l_partkey.device
    n = l_partkey.numel()
    sorted_keys, _ = torch.sort(part_keys)
    n_parts = sorted_keys.numel()

    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)

    if n == 0 or n_parts == 0:
        return torch.zeros((), dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_avg_kernel[grid](
        l_partkey, l_quantity,
        sorted_keys, sum_qty, cnt_qty,
        n, n_parts,
    )

    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    threshold = 0.2 * avg_qty

    out = torch.zeros(1, dtype=torch.float64, device=device)
    _K._q17_sum_kernel[grid](
        l_partkey, l_quantity, l_extendedprice,
        sorted_keys, threshold, out,
        n, n_parts,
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
