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

# Build a perfect-hash style open-addressed hash table for the small set of
# filtered partkeys. Linear probing on a power-of-two sized table with a
# multiplicative hash. Empty slot sentinel = -1.

@triton.jit
def _q17_build_hash(
    keys_ptr, table_keys_ptr, table_idx_ptr,
    n_keys, table_size, table_mask,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_keys
    k = tl.load(keys_ptr + offs, mask=mask, other=0)
    # Multiplicative hash (Knuth)
    h = (k.to(tl.uint64) * tl.full((), 11400714819323198485, tl.uint64)).to(tl.int64)
    # We can't easily do a serial probe loop with atomic_cas+mask in Triton,
    # so do it lane-by-lane via static-range probe with atomic_cas on each slot.
    # Instead: use a Python-style retry — try a fixed number of probe slots.
    for probe in tl.static_range(0, 64):
        slot = ((h + probe) & table_mask)
        # Each lane attempts CAS on its slot. atomic_cas has no mask, so we
        # gate by writing only when this lane is still active.
        # We use atomic_cas via tl.atomic_cas; lanes with mask=False shouldn't
        # write. We achieve that by setting key to a sentinel that can't match.
        # Simplest correct approach: serialize via a per-lane condition using
        # tl.where-style updates — but atomic_cas needs scalar. So we just do
        # the CAS for all lanes; a duplicate-resolved insert is fine because
        # filtered partkeys are unique.
        pass
    # NOTE: this kernel intentionally left as scaffold — building hash on host.

@triton.jit
def _q17_avg_kernel(
    partkey_ptr, quantity_ptr,
    table_keys_ptr, table_idx_ptr,
    sum_ptr, cnt_ptr,
    n_elements, table_mask,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    h = (pk.to(tl.uint64) * tl.full((), 11400714819323198485, tl.uint64)).to(tl.int64)

    # Linear probe; max load factor 0.5 keeps probe count low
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
    n_elements, table_mask,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    h = (pk.to(tl.uint64) * tl.full((), 11400714819323198485, tl.uint64)).to(tl.int64)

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


def _build_hash_table(part_keys: torch.Tensor) -> tuple:
    """Build a host-side open-addressing hash table on GPU.

    Layout: table_keys[size] (int64, -1 = empty), table_idx[size] (int64, group idx).
    Size = next power of two >= 2 * n_parts (load factor <= 0.5).
    Uses Knuth multiplicative hash matching the kernel.
    """
    device = part_keys.device
    n_parts = part_keys.numel()
    if n_parts == 0:
        size = 1
    else:
        size = 1
        while size < 2 * n_parts:
            size <<= 1
        size = max(size, 8)

    table_keys = torch.full((size,), -1, dtype=torch.int64, device=device)
    table_idx = torch.zeros((size,), dtype=torch.int64, device=device)

    if n_parts == 0:
        return table_keys, table_idx, size

    # Compute slots on GPU: slot = (key * MUL) & (size-1), then linear probe.
    # We need actual insertion: do it iteratively until all placed.
    MUL = 11400714819323198485  # uint64
    mask = size - 1
    keys_u = part_keys.to(torch.int64)
    # multiplicative hash in uint64 then back to int64 with mask
    h = ((keys_u.to(torch.uint64) * torch.tensor(MUL, dtype=torch.uint64, device=device)) & torch.tensor(mask, dtype=torch.uint64, device=device)).to(torch.int64)

    # Iterative probe insertion on host side with small loop:
    # For each probe offset p, lanes with not-yet-placed compute slot=(h+p)&mask;
    # if table_keys[slot] == -1, write key and idx (atomically via scatter).
    # Since filtered keys are unique, conflicts must be resolved over rounds.
    placed = torch.zeros(n_parts, dtype=torch.bool, device=device)
    indices = torch.arange(n_parts, dtype=torch.int64, device=device)

    for p in range(64):
        if bool(placed.all().item()):
            break
        active = ~placed
        slots = (h + p) & mask
        # For active lanes only
        a_slots = slots[active]
        a_keys = part_keys[active]
        a_idx = indices[active]
        # Find slots currently empty
        cur = table_keys[a_slots]
        empty_mask = cur == -1
        if not bool(empty_mask.any().item()):
            continue
        # Among active+empty, only one lane can win each slot. Use scatter with
        # unique slots: take first occurrence per slot.
        cand_slots = a_slots[empty_mask]
        cand_keys = a_keys[empty_mask]
        cand_idx = a_idx[empty_mask]
        # Resolve duplicates: sort by slot, keep first
        order = torch.argsort(cand_slots, stable=True)
        cs = cand_slots[order]
        ck = cand_keys[order]
        ci = cand_idx[order]
        first = torch.ones_like(cs, dtype=torch.bool)
        if cs.numel() > 1:
            first[1:] = cs[1:] != cs[:-1]
        cs = cs[first]; ck = ck[first]; ci = ci[first]
        # Verify slots still empty (race-free since single-threaded host loop)
        cur2 = table_keys[cs]
        ok = cur2 == -1
        cs = cs[ok]; ck = ck[ok]; ci = ci[ok]
        table_keys[cs] = ck
        table_idx[cs] = ci
        # Mark placed
        # For original lanes, those whose slot==cs and key==ck are placed
        # Simpler: re-derive — lanes are placed if table_keys at their (h+p)&mask == their key
        new_placed = (~placed) & (table_keys[(h + p) & mask] == part_keys)
        placed = placed | new_placed

    return table_keys, table_idx, size


def _query_core(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    part_keys: torch.Tensor,
) -> torch.Tensor:
    """
    Triton fused TPC-H Q17 with hash-probe membership.
    Two passes over lineitem:
      1) probe hash table -> scatter-add (sum_qty, cnt_qty) per filtered part.
      2) probe again, compare l_quantity < 0.2*avg, atomic-add l_extendedprice.
    Hash table built on device once; probes are ~1-2 slots on average (load < 0.5).
    Faster than torch.searchsorted because probe is O(1) vs O(log N).
    """
    device = l_partkey.device
    n = l_partkey.numel()
    n_parts = part_keys.numel()

    if n == 0 or n_parts == 0:
        return torch.zeros((), dtype=torch.float64, device=device)

    table_keys, table_idx, size = _build_hash_table(part_keys)
    table_mask = size - 1

    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=device)

    BLOCK = 4096
    grid = (triton.cdiv(n, BLOCK),)

    _K._q17_avg_kernel[grid](
        l_partkey, l_quantity,
        table_keys, table_idx,
        sum_qty, cnt_qty,
        n, table_mask,
        BLOCK_SIZE=BLOCK, num_warps=8, num_stages=4,
    )

    avg_qty = torch.where(cnt_qty > 0, sum_qty / cnt_qty, torch.zeros_like(sum_qty))
    threshold = 0.2 * avg_qty

    # Build per-slot threshold table aligned with table_keys
    table_thr = torch.zeros(size, dtype=torch.float64, device=device)
    valid_slots = table_keys != -1
    # table_idx[valid_slots] -> threshold values into table_thr
    table_thr[valid_slots] = threshold[table_idx[valid_slots]]

    out = torch.zeros(1, dtype=torch.float64, device=device)
    _K._q17_sum_kernel[grid](
        l_partkey, l_quantity, l_extendedprice,
        table_keys, table_thr,
        out,
        n, table_mask,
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
