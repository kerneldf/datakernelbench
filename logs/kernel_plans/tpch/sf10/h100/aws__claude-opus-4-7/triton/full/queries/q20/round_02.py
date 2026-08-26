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

@triton.jit
def _hash_pk_sk(pk, sk, MIX1, MIX2):
    # combine
    h = (pk * 0x9E3779B1) ^ sk
    h = (h ^ (h >> 33)) * MIX1
    h = (h ^ (h >> 33)) * MIX2
    h = h ^ (h >> 33)
    return h

@triton.jit
def _build_ht_one_kernel(
    ps_partkey_ptr, ps_suppkey_ptr,
    ht_key_ptr, ht_idx_ptr,
    n_ps,
    table_size,
    MIX1,
    MIX2,
):
    """One row per program; uses atomic_cas without mask (single lane)."""
    pid = tl.program_id(0)
    if pid >= n_ps:
        return
    pk = tl.load(ps_partkey_ptr + pid)
    sk = tl.load(ps_suppkey_ptr + pid)
    packed = (pk * 0x100000000) + sk
    h = _hash_pk_sk(pk, sk, MIX1, MIX2)
    mask_bits = table_size - 1
    slot = h & mask_bits
    for i in tl.static_range(0, 256):
        cur = (slot + i) & mask_bits
        old = tl.atomic_cas(ht_key_ptr + cur, -1, packed)
        if old == -1:
            tl.store(ht_idx_ptr + cur, pid)
            return
        if old == packed:
            return


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 3]
    ],
    key=["n_elements"],
)
@triton.jit
def _hash_aggregate_kernel(
    partkey_ptr, suppkey_ptr, quantity_ptr,
    ht_key_ptr,
    ht_qty_ptr,
    n_elements,
    table_size,
    MIX1,
    MIX2,
    BLOCK_SIZE: tl.constexpr,
):
    """Probe HT for each lineitem row; atomic_add l_quantity into matching slot."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=0)
    sk = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    h = _hash_pk_sk(pk, sk, MIX1, MIX2)
    mask_bits = table_size - 1
    slot = h & mask_bits
    packed = (pk * 0x100000000) + sk

    active = mask
    for i in tl.static_range(0, 64):
        cur_slot = (slot + i) & mask_bits
        ht_key = tl.load(ht_key_ptr + cur_slot, mask=active, other=-1)
        match = active & (ht_key == packed)
        tl.atomic_add(ht_qty_ptr + cur_slot, tl.where(match, qty, 0.0), mask=match)
        # stop probing if matched, or slot is empty (key not in PS)
        empty = ht_key == -1
        active = active & (~match) & (~empty)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 3]
    ],
    key=["n_slots"],
)
@triton.jit
def _final_filter_kernel(
    ps_availqty_ptr,
    ht_idx_ptr,
    ht_qty_ptr,
    out_suppkey_ptr,
    out_count_ptr,
    ps_suppkey_ptr,
    n_slots,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_slots

    ps_idx = tl.load(ht_idx_ptr + offs, mask=mask, other=-1)
    occ = mask & (ps_idx >= 0)
    sum_qty = tl.load(ht_qty_ptr + offs, mask=occ, other=0.0)
    avail = tl.load(ps_availqty_ptr + ps_idx, mask=occ, other=0)
    avail_f = avail.to(tl.float64)
    keep = occ & (sum_qty > 0.0) & (avail_f > 0.5 * sum_qty)
    sk = tl.load(ps_suppkey_ptr + ps_idx, mask=keep, other=0)

    n_keep = tl.sum(keep.to(tl.int32))
    base = tl.atomic_add(out_count_ptr, n_keep)
    keep_i = keep.to(tl.int32)
    pos = tl.cumsum(keep_i, 0) - keep_i
    write_idx = base + pos
    tl.store(out_suppkey_ptr + write_idx, sk, mask=keep)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()

# Mixers as signed int64 (avoid >2^63-1 literals in kernel source)
_MIX1 = int.from_bytes((0xff51afd7ed558ccd).to_bytes(8, "little", signed=False), "little", signed=True)
_MIX2 = int.from_bytes((0xc4ceb9fe1a85ec53).to_bytes(8, "little", signed=False), "little", signed=True)


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q20 — suppliers in <nation_name> with excess inventory of parts
         whose name starts with <name_prefix> during [shipdate_lo, shipdate_hi).

    Description:
      * cuDF: small dim filters/joins (part-name prefix, supplier⋈nation, partsupp⋈part,
        lineitem shipdate filter), and final string sort/projection of s_name/s_address.
      * Triton fused GPU path:
          1) Build open-addressed hash table over (ps_partkey, ps_suppkey) → ps row index.
          2) Single fused probe over filtered lineitem: atomic_add l_quantity into the
             matching slot's accumulator. Misses (empty slot) terminate probing fast.
          3) Single pass over slots: keep where avail > 0.5*sum && sum>0; compact suppkeys
             via per-block prefix-sum + atomic_add base index.
        Avoids reference's torch.unique on a 2D pair tensor (sort over 2*(Nps+Nli) rows).

    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate (YYYY-MM-DD).
        shipdate_hi (str): exclusive upper bound on l_shipdate (YYYY-MM-DD).
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # ----- Part filter (cuDF strings) -----
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # ----- partsupp ⋈ filtered_part -----
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]].reset_index(drop=True)

    # ----- supplier ⋈ nation -----
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    n_ps = len(filtered_partsupp)
    if n_ps == 0 or len(supplier_in_nation) == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    # ----- lineitem shipdate filter (cuDF) -----
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # ----- Tensors -----
    ps_partkey = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    l_partkey = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    device = ps_partkey.device

    # ----- Hash table over ps -----
    table_size = max(_next_pow2(int(n_ps * 2)), 16)
    ht_key = torch.full((table_size,), -1, dtype=torch.int64, device=device)
    ht_idx = torch.full((table_size,), -1, dtype=torch.int64, device=device)
    ht_qty = torch.zeros(table_size, dtype=torch.float64, device=device)

    grid_build = (n_ps,)
    _K._build_ht_one_kernel[grid_build](
        ps_partkey, ps_suppkey, ht_key, ht_idx, n_ps, table_size, _MIX1, _MIX2,
    )

    n_li = l_partkey.numel()
    if n_li > 0:
        grid_agg = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
        _K._hash_aggregate_kernel[grid_agg](
            l_partkey, l_suppkey, l_quantity,
            ht_key, ht_qty,
            n_li, table_size, _MIX1, _MIX2,
        )

    out_suppkey = torch.empty(table_size, dtype=torch.int64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    grid_fin = lambda meta: (triton.cdiv(table_size, meta["BLOCK_SIZE"]),)
    _K._final_filter_kernel[grid_fin](
        ps_availqty, ht_idx, ht_qty,
        out_suppkey, out_count,
        ps_suppkey,
        table_size,
    )
    n_qual = int(out_count.item())
    if n_qual == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    qual_supp = out_suppkey[:n_qual]
    unique_qual = torch.unique(qual_supp)

    s_suppkey = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    supp_mask = torch.isin(s_suppkey, unique_qual)
    selected_idx = torch.nonzero(supp_mask, as_tuple=False).squeeze(-1)

    if selected_idx.numel() == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    sel_cudf = cudf.Series(selected_idx)
    result = supplier_in_nation.iloc[sel_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
