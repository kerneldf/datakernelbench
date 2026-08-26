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
    table_keys_ptr, table_idx_ptr,
    sum_ptr, cnt_ptr,
    n_elements, table_mask, MUL,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    h = (pk.to(tl.uint64) * MUL).to(tl.int64)

    found_idx = tl.full(pk.shape, -1, dtype=tl.int64)
    done = ~mask
    for probe in tl.static_range(0, 32):
        slot = (h + probe) & table_mask
        slot_safe = tl.where(done, 0, slot)
        tk = tl.load(table_keys_ptr + slot_safe, mask=~done, other=-1)
        hit = (~done) & (tk == pk)
        miss_empty = (~done) & (tk == -1)
        ti = tl.load(table_idx_ptr + slot_safe, mask=hit, other=0)
        found_idx = tl.where(hit, ti, found_idx)
        done = done | hit | miss_empty

    keep = mask & (found_idx >= 0)
    idx_safe = tl.where(keep, found_idx, 0)
    qty = tl.load(quantity_ptr + offs, mask=keep, other=0.0)
    tl.atomic_add(sum_ptr + idx_safe, qty, mask=keep)
    tl.atomic_add(cnt_ptr + idx_safe, tl.where(keep, 1.0, 0.0), mask=keep)


@triton.jit
def _q17_sum_kernel(
    partkey_ptr, quantity_ptr, price_ptr,
    table_keys_ptr, table_thr_ptr,
    out_ptr,
    n_elements, table_mask, MUL,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    h = (pk.to(tl.uint64) * MUL).to(tl.int64)

    thr = tl.zeros(pk.shape, dtype=tl.float64)
    has = tl.zeros(pk.shape, dtype=tl.int1)
    done = ~mask
    for probe in tl.static_range(0, 32):
        slot = (h + probe) & table_mask
        slot_safe = tl.where(done, 0, slot)
        tk = tl.load(table_keys_ptr + slot_safe, mask=~done, other=-1)
        hit = (~done) & (tk == pk)
        miss_empty = (~done) & (tk == -1)
        t = tl.load(table_thr_ptr + slot_safe, mask=hit, other=0.0)
        thr = tl.where(hit, t, thr)
        has = has | hit
        done = done | hit | miss_empty

    qty = tl.load(quantity_ptr + offs, mask=has, other=0.0)
    keep = has & (qty < thr)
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

_MUL_U64 = 11400714819323198485  # Knuth multiplicative hash constant (uint64)


def _build_hash_table_host(part_keys: torch.Tensor) -> tuple:
    """Build open-addressed hash table on GPU using torch ops only.

    Uses int64 arithmetic with low-32-bit masking to avoid uint64 mul.
    Hash: h = (key * MUL_LOW32) ^ (key >> 17), then mask with (size-1).
    Same hash must be used in kernels via the MUL arg path; instead we
    precompute `slot` for each part on host and store directly.
    """
    device = part_keys.device
    n_parts = int(part_keys.numel())
    if n_parts == 0:
        return (torch.full((1,), -1, dtype=torch.int64, device=device),
                torch.zeros((1,), dtype=torch.int64, device=device), 1)

    size = 1
    while size < 2 * n_parts:
        size <<= 1
    if size < 8:
        size = 8

    # Compute hash on host using int64 (Triton uses uint64 mul which wraps mod 2^64;
    # we replicate by doing int64 mul and masking the low 64 bits — torch int64 mul
    # already wraps mod 2^64 with the same bit pattern as uint64 mul).
    mul_signed = _MUL_U64 - (1 << 64)  # negative int64 with same bit pattern
    mul_t = torch.tensor(mul_signed, dtype=torch.int64, device=device)
    h = (part_keys * mul_t) & (size - 1)  # int64; low bits identical to uint64 hash

    table_keys = torch.full((size,), -1, dtype=torch.int64, device=device)
    table_idx = torch.full((size,), -1, dtype=torch.int64, device=device)

    # Iterative probe insertion: for each probe offset, place keys not yet placed.
    placed = torch.zeros(n_parts, dtype=torch.bool, device=device)
    indices = torch.arange(n_parts, dtype=torch.int64, device=device)
    mask_val = size - 1

    for p in range(64):
        active = ~placed
        n_active = int(active.sum().item())
        if n_active == 0:
            break
        slots = (h + p) & mask_val  # int64
        a_slots = slots[active]
        a_keys = part_keys[active]
        a_idx = indices[active]

        cur = table_keys[a_slots]
        empty = cur == -1
        if int(empty.sum().item()) == 0:
            continue

        cs = a_slots[empty]
        ck = a_keys[empty]
        ci = a_idx[empty]

        # Resolve duplicate target slots: keep first occurrence per slot.
        order = torch.argsort(cs, stable=True)
        cs_o = cs[order]
        ck_o = ck[order]
        ci_o = ci[order]
        first = torch.ones_like(cs_o, dtype=torch.bool)
        if cs_o.numel() > 1:
            first[1:] = cs_o[1:] != cs_o[:-1]
        cs_w = cs_o[first]
        ck_w = ck_o[first]
        ci_w = ci_o[first]

        table_keys[cs_w] = ck_w
        table_idx[cs_w] = ci_w

        # Mark placed: those active lanes whose (h+p) slot now holds their key.
        new_slots = (h + p) & mask_val
        new_placed = (~placed) & (table_keys[new_slots] == part_keys)
        placed = placed | new_placed

    return table_keys, table_idx, size


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Triton fused TPC-H Q17 with O(1) hash-probe membership.
    Two passes over lineitem:
      1) probe -> scatter-add (sum_qty, cnt_qty) per matched filtered part.
      2) probe -> compare l_quantity < 0.2*avg, atomic-add price.
    Hash table built once on host using torch ops; kernels probe with same
    Knuth multiplicative hash (int64 mul wraps identically to uint64).
    """
    device = l_partkey.device
    n = int(l_partkey.numel())
    n_parts = int(part_keys.numel())

    if n == 0 or n_parts == 0:
        return torch.zeros((), dtype=torch.float64, device=device)

    table_keys, table_idx, size = _build_hash_table_host(part_keys)
    table_mask = size - 1

    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)

    BLOCK = 4096
    grid = (triton.cdiv(n, BLOCK),)

    _K._q17_avg_kernel[grid](
        l_partkey, l_quantity,
        table_keys, table_idx,
        sum_qty, cnt_qty,
        n, table_mask, _MUL_U64,
        BLOCK_SIZE=BLOCK, num_warps=8, num_stages=4,
    )

    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    threshold = 0.2 * avg_qty

    table_thr = torch.zeros(size, dtype=torch.float64, device=device)
    valid = table_keys != -1
    if bool(valid.any().item()):
        table_thr[valid] = threshold[table_idx[valid].clamp(min=0)]

    out = torch.zeros(1, dtype=torch.float64, device=device)
    _K._q17_sum_kernel[grid](
        l_partkey, l_quantity, l_extendedprice,
        table_keys, table_thr,
        out,
        n, table_mask, _MUL_U64,
        BLOCK_SIZE=BLOCK, num_warps=8, num_stages=4,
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
