import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk at import time
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Pass 1: For each lineitem whose partkey is in the filtered-part set,
#         accumulate sum_qty and count_qty per part-slot.
#         The mapping partkey → slot (0..n_parts-1) is pre-built on the host
#         via hash table (open addressing) stored as two arrays:
#           ht_keys[i], ht_vals[i]   (int64 key, int32 slot; -1 = empty)
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w  in [4, 8]
        for s  in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["sum_qty_ptr", "cnt_qty_ptr"],
)
@triton.jit
def _q17_pass1_kernel(
    partkey_ptr,          # int64[n_elements]  – l_partkey
    quantity_ptr,         # float64[n_elements] – l_quantity
    ht_keys_ptr,          # int64[ht_size]
    ht_vals_ptr,          # int32[ht_size]
    ht_mask,              # int64 mask = ht_size - 1  (power-of-2)
    sum_qty_ptr,          # float64[n_parts]  – output
    cnt_qty_ptr,          # float64[n_parts]  – output
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk  = tl.load(partkey_ptr  + offs, mask=mask, other=-1)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # probe hash table – unrolled linear-probing (up to 16 steps)
    slot = tl.full([BLOCK_SIZE], -1, dtype=tl.int32)
    found = tl.full([BLOCK_SIZE], 0, dtype=tl.int1)
    probe = (pk & ht_mask).to(tl.int64)

    for _step in tl.static_range(16):
        still = mask & (~found)
        k_stored = tl.load(ht_keys_ptr + probe, mask=still, other=-2)
        hit   = still & (k_stored == pk)
        empty = still & (k_stored == -1)
        v     = tl.load(ht_vals_ptr + probe, mask=hit, other=-1)
        slot  = tl.where(hit, v.to(tl.int32), slot)
        found = found | hit | empty
        probe = (probe + 1) & ht_mask

    active = mask & (slot >= 0)
    tl.atomic_add(sum_qty_ptr + slot, tl.where(active, qty, 0.0), mask=active)
    tl.atomic_add(cnt_qty_ptr + slot, tl.where(active, 1.0, 0.0), mask=active)


# ---------------------------------------------------------------------------
# Pass 2: For each lineitem in the filtered-part set,
#         test l_quantity < 0.2 * avg_qty[slot] and accumulate price.
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w  in [4, 8]
        for s  in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q17_pass2_kernel(
    partkey_ptr,          # int64[n_elements]
    quantity_ptr,         # float64[n_elements]
    price_ptr,            # float64[n_elements]
    ht_keys_ptr,          # int64[ht_size]
    ht_vals_ptr,          # int32[ht_size]
    ht_mask,              # int64
    avg_qty_ptr,          # float64[n_parts]  – 0.2 * avg already applied
    out_ptr,              # float64[1]
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk  = tl.load(partkey_ptr  + offs, mask=mask, other=-1)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # probe hash table
    slot  = tl.full([BLOCK_SIZE], -1, dtype=tl.int32)
    found = tl.full([BLOCK_SIZE], 0, dtype=tl.int1)
    probe = (pk & ht_mask).to(tl.int64)

    for _step in tl.static_range(16):
        still   = mask & (~found)
        k_stored = tl.load(ht_keys_ptr + probe, mask=still, other=-2)
        hit   = still & (k_stored == pk)
        empty = still & (k_stored == -1)
        v     = tl.load(ht_vals_ptr + probe, mask=hit, other=-1)
        slot  = tl.where(hit, v.to(tl.int32), slot)
        found = found | hit | empty
        probe = (probe + 1) & ht_mask

    active  = mask & (slot >= 0)
    thresh  = tl.load(avg_qty_ptr + slot, mask=active, other=1e300)
    keep    = active & (qty < thresh)
    price   = tl.load(price_ptr + offs, mask=keep, other=0.0)
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price, 0.0)))
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path = os.path.join(tmpdir, "_q17_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q17_kernels", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()   # compile once at import


# ---------------------------------------------------------------------------
# Host-side hash-table builder (open addressing, power-of-2 size)
# ---------------------------------------------------------------------------

def _build_hash_table(
    keys: torch.Tensor,          # int64, length n_parts, unique
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Build a GPU-resident open-addressing hash table mapping each key → slot index.
    Returns (ht_keys, ht_vals, ht_mask) where ht_mask = ht_size - 1.
    Empty sentinel = -1 in both arrays.
    """
    n = keys.numel()
    # size = next power-of-2 ≥ 2n  (load factor ≤ 0.5)
    ht_size = 1
    while ht_size < 2 * n:
        ht_size <<= 1

    ht_keys = torch.full((ht_size,), -1, dtype=torch.int64,  device=device)
    ht_vals = torch.full((ht_size,), -1, dtype=torch.int32,  device=device)
    ht_mask_val = ht_size - 1

    # Insert on CPU then upload (n_parts is small, ~few thousand)
    keys_cpu = keys.cpu().numpy()
    hk = np.full(ht_size, -1, dtype=np.int64)
    hv = np.full(ht_size, -1, dtype=np.int32)
    mask = ht_mask_val
    for slot_idx, k in enumerate(keys_cpu):
        h = int(k) & mask
        while hk[h] != -1:
            h = (h + 1) & mask
        hk[h] = k
        hv[h] = slot_idx

    ht_keys = torch.as_tensor(hk, dtype=torch.int64,  device=device)
    ht_vals = torch.as_tensor(hv, dtype=torch.int32,  device=device)
    return ht_keys, ht_vals, ht_mask_val


# ---------------------------------------------------------------------------
# Launcher helpers
# ---------------------------------------------------------------------------

def _launch_pass1(
    l_partkey:  torch.Tensor,   # int64[N]
    l_quantity: torch.Tensor,   # float64[N]
    ht_keys:    torch.Tensor,   # int64[ht_size]
    ht_vals:    torch.Tensor,   # int32[ht_size]
    ht_mask:    int,
    n_parts:    int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass 1: accumulate sum_qty / cnt_qty per part slot."""
    n = l_partkey.numel()
    dev = l_partkey.device
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=dev)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=dev)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_pass1_kernel[grid](
        l_partkey, l_quantity,
        ht_keys, ht_vals, ht_mask,
        sum_qty, cnt_qty,
        n,
    )
    return sum_qty, cnt_qty


def _launch_pass2(
    l_partkey:       torch.Tensor,   # int64[N]
    l_quantity:      torch.Tensor,   # float64[N]
    l_extendedprice: torch.Tensor,   # float64[N]
    ht_keys:         torch.Tensor,
    ht_vals:         torch.Tensor,
    ht_mask:         int,
    avg_qty:         torch.Tensor,   # float64[n_parts]  (= 0.2 * avg)
) -> torch.Tensor:
    """Pass 2: filter l_quantity < threshold and accumulate price."""
    n = l_partkey.numel()
    dev = l_partkey.device
    out = torch.zeros(1, dtype=torch.float64, device=dev)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_pass2_kernel[grid](
        l_partkey, l_quantity, l_extendedprice,
        ht_keys, ht_vals, ht_mask,
        avg_qty, out,
        n,
    )
    return out.squeeze(0)


# ---------------------------------------------------------------------------
# run_query
# ---------------------------------------------------------------------------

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
        TPC-H Q17.  Computes the average yearly revenue from small-quantity
        orders for parts matching a given brand and container.

        Pipeline:
          1. cuDF: filter part table (string predicates) → extract p_partkey.
          2. Host: build GPU-resident open-addressing hash table
                   (partkey → contiguous slot index).  n_parts is O(thousands)
                   so CPU insertion is negligible.
          3. Triton pass 1 (_q17_pass1_kernel): single fused scan of all
                   60 M lineitem rows; for each row, probe hash table in
                   registers, accumulate sum_qty / cnt_qty per slot via
                   atomic_add.  Memory-bound; one HBM pass.
          4. Host: compute threshold[slot] = 0.2 * sum_qty[slot] / cnt_qty[slot].
          5. Triton pass 2 (_q17_pass2_kernel): second fused scan; probe HT,
                   test quantity < threshold, conditional load of price,
                   accumulate global sum via atomic_add.  Memory-bound; one
                   HBM pass.
          6. Return float(sum / 7.0).

        This replaces the reference's eager-torch pipeline (sort, searchsorted,
        4× scatter_add, index masking) with two fully-fused Triton kernels that
        each read the ~60 M-row lineitem columns in a single coalesced HBM pass,
        keeping only the columns needed in each pass and doing all predicate
        evaluation in registers.

    Params:
        brand_val     (str): p_brand filter literal.
        container_val (str): p_container filter literal.
    """
    df_lineitem = tables["lineitem"]
    df_part     = tables["part"]

    # ---- cuDF: filter parts (string columns, small table) ------------------
    part_mask   = (
        (df_part["p_brand"] == brand_val) &
        (df_part["p_container"] == container_val)
    )
    df_part_f   = df_part[part_mask]

    n_parts = int(len(df_part_f))
    if n_parts == 0:
        return 0.0

    # ---- Tensors -----------------------------------------------------------
    dev = torch.device("cuda")

    part_keys = torch.as_tensor(
        df_part_f["p_partkey"].to_cupy(), dtype=torch.int64
    )

    l_partkey_t       = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(),
                                        dtype=torch.int64)
    l_quantity_t      = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(),
                                        dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(),
                                        dtype=torch.float64)

    # ---- Build hash table (CPU insert → GPU upload) ------------------------
    ht_keys, ht_vals, ht_mask = _build_hash_table(part_keys, dev)

    # ---- Pass 1: accumulate sum_qty / cnt_qty per part slot ----------------
    sum_qty, cnt_qty = _launch_pass1(
        l_partkey_t, l_quantity_t,
        ht_keys, ht_vals, ht_mask,
        n_parts,
    )

    # ---- Compute threshold = 0.2 * avg_qty on device -----------------------
    safe_cnt  = torch.clamp(cnt_qty, min=1.0)   # avoid div-by-zero
    avg_qty   = torch.where(cnt_qty > 0,
                            0.2 * sum_qty / safe_cnt,
                            torch.full_like(sum_qty, 1e300))

    # ---- Pass 2: filter & accumulate price ---------------------------------
    total = _launch_pass2(
        l_partkey_t, l_quantity_t, l_extendedprice_t,
        ht_keys, ht_vals, ht_mask,
        avg_qty,
    )

    return float(total.item()) / 7.0
