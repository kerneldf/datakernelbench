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

# Pass 1: accumulate sum_qty and count per part-slot.
# Input rows are already filtered to those whose partkey is in the part set.
# slot_ptr[i] gives the contiguous slot (0..n_parts-1) for row i.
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
    slot_ptr,      # int32[n_elements]
    qty_ptr,       # float64[n_elements]
    sum_qty_ptr,   # float64[n_parts]  – output (reset_to_zero)
    cnt_qty_ptr,   # float64[n_parts]  – output (reset_to_zero)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    slot = tl.load(slot_ptr + offs, mask=mask, other=0).to(tl.int32)
    qty  = tl.load(qty_ptr  + offs, mask=mask, other=0.0)
    tl.atomic_add(sum_qty_ptr + slot, tl.where(mask, qty, 0.0), mask=mask)
    tl.atomic_add(cnt_qty_ptr + slot, tl.where(mask, 1.0, 0.0), mask=mask)


# Pass 2: for each filtered row, check qty < threshold[slot] and sum price.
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
    slot_ptr,      # int32[n_elements]
    qty_ptr,       # float64[n_elements]
    price_ptr,     # float64[n_elements]
    thresh_ptr,    # float64[n_parts]  (= 0.2 * avg_qty)
    out_ptr,       # float64[1]        – output (reset_to_zero)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    slot   = tl.load(slot_ptr   + offs, mask=mask, other=0).to(tl.int32)
    qty    = tl.load(qty_ptr    + offs, mask=mask, other=0.0)
    thresh = tl.load(thresh_ptr + slot, mask=mask, other=0.0)
    keep   = mask & (qty < thresh)
    price  = tl.load(price_ptr  + offs, mask=keep, other=0.0)
    tl.atomic_add(out_ptr, tl.sum(tl.where(keep, price, 0.0)))
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q17_triton_")
    path   = os.path.join(tmpdir, "_q17_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q17_kernels", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------

def _launch_pass1(
    slot:     torch.Tensor,   # int32[M]
    qty:      torch.Tensor,   # float64[M]
    n_parts:  int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev     = slot.device
    n       = slot.numel()
    sum_qty = torch.zeros(n_parts, dtype=torch.float64, device=dev)
    cnt_qty = torch.zeros(n_parts, dtype=torch.float64, device=dev)
    grid    = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_pass1_kernel[grid](slot, qty, sum_qty, cnt_qty, n)
    return sum_qty, cnt_qty


def _launch_pass2(
    slot:   torch.Tensor,   # int32[M]
    qty:    torch.Tensor,   # float64[M]
    price:  torch.Tensor,   # float64[M]
    thresh: torch.Tensor,   # float64[n_parts]
) -> torch.Tensor:
    dev = slot.device
    n   = slot.numel()
    out = torch.zeros(1, dtype=torch.float64, device=dev)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q17_pass2_kernel[grid](slot, qty, price, thresh, out, n)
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
        TPC-H Q17. Computes average yearly revenue for small-quantity orders
        of parts matching a brand/container pair.

        Pipeline:
          1. cuDF: filter part table on p_brand / p_container (string ops,
             small table ~2 M rows → typically a few thousand matches).
          2. Host (torch): sort filtered part keys; use searchsorted on the
             full l_partkey column (60 M rows) to find membership and assign
             a contiguous slot index in O(N log K) – fast, no HT kernel needed.
          3. Triton pass 1: fused scan over matched lineitem rows (slot, qty)
             → per-slot sum_qty and count via atomic_add.  Memory-bound, one
             HBM pass over the filtered subset.
          4. Host: compute threshold[slot] = 0.2 * sum_qty / cnt_qty.
          5. Triton pass 2: fused scan over the same matched rows (slot, qty,
             price) → qty < threshold guard, accumulate price via atomic_add.
             Memory-bound, one HBM pass.
          6. Return float(total / 7.0).

        Two Triton kernels operate on the already-filtered subset, keeping HBM
        traffic minimal and avoiding expensive hash-table probes inside kernels.

    Params:
        brand_val     (str): p_brand filter literal.
        container_val (str): p_container filter literal.
    """
    df_lineitem = tables["lineitem"]
    df_part     = tables["part"]

    # ------------------------------------------------------------------ cuDF
    part_mask = (
        (df_part["p_brand"] == brand_val) &
        (df_part["p_container"] == container_val)
    )
    df_part_f = df_part[part_mask]
    n_parts   = int(len(df_part_f))
    if n_parts == 0:
        return 0.0

    # --------------------------------------------------------- build tensors
    dev = torch.device("cuda")

    # Sorted part keys (contiguous slot = position in sorted array)
    part_keys_t = torch.as_tensor(
        df_part_f["p_partkey"].to_cupy(), dtype=torch.int64
    )
    sorted_keys, _ = torch.sort(part_keys_t)   # shape [n_parts]

    l_partkey_t = torch.as_tensor(
        df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64
    )

    # -------- membership test via searchsorted (fast GPU primitive) ---------
    # idx[i] = insertion point; row i belongs iff sorted_keys[idx[i]] == l_partkey[i]
    idx        = torch.searchsorted(sorted_keys, l_partkey_t)            # int64
    idx_clamp  = idx.clamp(max=n_parts - 1)
    in_part    = sorted_keys[idx_clamp] == l_partkey_t                   # bool

    # Gather filtered subset (avoids loading all columns in Triton kernels)
    sel_slot  = idx_clamp[in_part].to(torch.int32)                       # slot index

    l_qty_all   = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(),       dtype=torch.float64)
    l_price_all = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(),  dtype=torch.float64)

    sel_qty   = l_qty_all[in_part]
    sel_price = l_price_all[in_part]

    m = sel_slot.numel()
    if m == 0:
        return 0.0

    # ------------------------------------------------------------ Triton P1
    sum_qty, cnt_qty = _launch_pass1(sel_slot, sel_qty, n_parts)

    # ----------------------------------------- compute per-slot threshold --
    safe_cnt = cnt_qty.clamp(min=1.0)
    thresh   = torch.where(cnt_qty > 0,
                           0.2 * sum_qty / safe_cnt,
                           torch.full_like(sum_qty, 1e300))

    # ------------------------------------------------------------ Triton P2
    total = _launch_pass2(sel_slot, sel_qty, sel_price, thresh)

    return float(total.item()) / 7.0
