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

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 3, 4]
    ],
    key=["n_elements", "table_size"],
)
@triton.jit
def _hash_aggregate_kernel(
    partkey_ptr, suppkey_ptr, quantity_ptr,
    ht_key_ptr,        # int64: composite key (partkey << 32) | suppkey or sentinel
    ht_qty_ptr,        # float64 accumulator
    n_elements,
    table_size,
    BLOCK_SIZE: tl.constexpr,
):
    """Hash-aggregate l_quantity by (partkey, suppkey) using open-addressed table.
    Only inserts/updates entries for keys that already exist in ps table (pre-filled with sentinel-key=PS pairs)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    pk = tl.load(partkey_ptr + offs, mask=mask, other=0)
    sk = tl.load(suppkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # composite key: combine partkey and suppkey
    key = (pk << 17) ^ sk  # used only for hashing
    # hash mix (splitmix-ish)
    h = key
    h = (h ^ (h >> 33)) * 0xff51afd7ed558ccd
    h = (h ^ (h >> 33)) * 0xc4ceb9fe1a85ec53
    h = h ^ (h >> 33)
    # convert to non-negative slot
    slot = h & (table_size - 1)

    # We need to find slot where ht_key matches (pk,sk). Encode key as pk*P + sk where collisions don't matter
    # since we use both partkey and suppkey; store packed_key = pk * BIG + sk
    # But that may overflow. Use a separate (pk, sk) check... For simplicity store packed = pk*0x100000000 + sk (suppkey fits in 32 bits for TPCH SF10).
    packed = (pk * 0x100000000) + sk

    # Linear probe in static_range
    for i in tl.static_range(0, 64):
        cur_slot = (slot + i) & (table_size - 1)
        ht_key = tl.load(ht_key_ptr + cur_slot, mask=mask, other=-1)
        match = mask & (ht_key == packed)
        # atomic add for matched lanes
        tl.atomic_add(ht_qty_ptr + cur_slot, tl.where(match, qty, 0.0), mask=match)
        # mark lane as done
        mask = mask & (~match) & (ht_key != -1)  # continue probing only if slot was occupied (non-empty) and not matched
        # If ht_key == -1 (sentinel/empty), key isn't in PS → skip this row entirely (no need to keep probing).
        # Already excluded above by `ht_key != -1`.

@triton.jit
def _build_ht_kernel(
    ps_partkey_ptr, ps_suppkey_ptr,
    ht_key_ptr, ht_idx_ptr,
    n_ps,
    table_size,
    BLOCK_SIZE: tl.constexpr,
):
    """Build hash table mapping (partkey, suppkey) -> ps row index using open addressing + atomic_cas."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps

    for j in tl.static_range(0, 1):
        pass

    # Process one element per program for atomic_cas (no mask supported)
    # We instead loop over BLOCK_SIZE lanes serially via static_range using a single thread per row.

@triton.jit
def _build_ht_one_kernel(
    ps_partkey_ptr, ps_suppkey_ptr,
    ht_key_ptr, ht_idx_ptr,
    n_ps,
    table_size,
):
    """One row per program; uses atomic_cas without mask (single lane)."""
    pid = tl.program_id(0)
    if pid >= n_ps:
        return
    pk = tl.load(ps_partkey_ptr + pid)
    sk = tl.load(ps_suppkey_ptr + pid)
    packed = (pk * 0x100000000) + sk
    key = (pk << 17) ^ sk
    h = key
    h = (h ^ (h >> 33)) * 0xff51afd7ed558ccd
    h = (h ^ (h >> 33)) * 0xc4ceb9fe1a85ec53
    h = h ^ (h >> 33)
    slot = h & (table_size - 1)
    # linear probe
    for i in tl.static_range(0, 256):
        cur = (slot + i) & (table_size - 1)
        old = tl.atomic_cas(ht_key_ptr + cur, -1, packed)
        if old == -1:
            tl.store(ht_idx_ptr + cur, pid)
            return
        if old == packed:
            # duplicate ps key (shouldn't happen but be safe); store smaller idx
            return

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 3]
    ],
    key=["n_ps"],
)
@triton.jit
def _final_filter_kernel(
    ps_availqty_ptr,    # int64
    ht_idx_ptr,         # int64: ps row index per slot (or -1)
    ht_qty_ptr,         # float64: aggregated qty per slot
    ht_key_ptr,         # int64: occupancy
    out_suppkey_ptr,    # int64 output buffer (size = table_size)
    out_count_ptr,      # int64 counter
    ps_suppkey_ptr,     # int64
    n_ps,               # number of slots
    BLOCK_SIZE: tl.constexpr,
):
    """For each occupied slot, check ps_availqty > 0.5 * sum_qty AND sum_qty > 0; emit suppkey."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps

    ps_idx = tl.load(ht_idx_ptr + offs, mask=mask, other=-1)
    occ = mask & (ps_idx >= 0)
    sum_qty = tl.load(ht_qty_ptr + offs, mask=occ, other=0.0)
    avail = tl.load(ps_availqty_ptr + ps_idx, mask=occ, other=0)
    avail_f = avail.to(tl.float64)
    keep = occ & (sum_qty > 0.0) & (avail_f > 0.5 * sum_qty)
    sk = tl.load(ps_suppkey_ptr + ps_idx, mask=keep, other=0)

    # compact write
    n_keep = tl.sum(keep.to(tl.int32))
    base = tl.atomic_add(out_count_ptr, n_keep)
    # prefix-sum within block to position
    keep_i = keep.to(tl.int32)
    # exclusive scan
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
    SQL: TPC-H Q20 — suppliers in <nation_name> with excess inventory of parts whose
         name starts with <name_prefix> during [shipdate_lo, shipdate_hi).

    Description:
      * cuDF handles: small dim filters/joins (part name prefix, nation join, supplier-by-nation,
        ps merge with filtered part), and final string sort/projection of s_name/s_address.
      * Triton fused GPU path:
          1) Build an open-addressed hash table over the filtered partsupp keys
             ((ps_partkey, ps_suppkey) packed → pow2 slot table).
          2) Single fused scan over filtered lineitem (already filtered by shipdate range
             as int32 epoch days inside cuDF — cheap & vectorized): probe HT and atomic_add
             l_quantity into the slot's accumulator. Rows whose key is not in PS exit early.
          3) Single pass over HT slots: compute keep = avail > 0.5*sum && sum>0, compact
             qualifying suppkeys with a block-prefix-sum into an output buffer.
      * vs. reference: avoids torch.unique on 2D pairs (which builds 2*(Nps+Nli) row buffer
        plus a sort) — instead one HT build + one streaming probe → fewer HBM passes.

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

    # ----- supplier ⋈ nation (cuDF) -----
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    n_ps = len(filtered_partsupp)
    if n_ps == 0 or len(supplier_in_nation) == 0:
        empty = supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)
        return empty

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

    # Build HT: one program per ps row (atomic_cas needs single lane)
    grid_build = (n_ps,)
    _K._build_ht_one_kernel[grid_build](
        ps_partkey, ps_suppkey, ht_key, ht_idx, n_ps, table_size,
    )

    # Probe + aggregate from lineitem
    n_li = l_partkey.numel()
    if n_li > 0:
        grid_agg = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
        _K._hash_aggregate_kernel[grid_agg](
            l_partkey, l_suppkey, l_quantity,
            ht_key, ht_qty,
            n_li, table_size,
        )

    # Final filter & compact qualifying suppkeys
    out_suppkey = torch.empty(table_size, dtype=torch.int64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    grid_fin = lambda meta: (triton.cdiv(table_size, meta["BLOCK_SIZE"]),)
    _K._final_filter_kernel[grid_fin](
        ps_availqty, ht_idx, ht_qty, ht_key,
        out_suppkey, out_count,
        ps_suppkey,
        table_size,
    )
    n_qual = int(out_count.item())
    if n_qual == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    qual_supp = out_suppkey[:n_qual]
    unique_qual = torch.unique(qual_supp)

    # Probe supplier list
    s_suppkey = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    supp_mask = torch.isin(s_suppkey, unique_qual)
    selected_idx = torch.nonzero(supp_mask, as_tuple=False).squeeze(-1)

    if selected_idx.numel() == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]].reset_index(drop=True)

    # Materialize result
    sel_cudf = cudf.Series(selected_idx)
    result = supplier_in_nation.iloc[sel_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
