import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# All Triton kernels live in this string and are loaded from disk so that
# Triton's @triton.jit can parse real source. The hot path uses a vectorized
# per-block scan (no Python control-flow over runtime tl values), with
# atomic_cas / atomic_add for hash-table inserts and aggregation.

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _build_ht_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ht_partkey_ptr,
    ht_suppkey_ptr,
    ht_idx_ptr,
    n_ps,
    table_mask,
    BLOCK_SIZE: tl.constexpr,
    MAX_PROBES: tl.constexpr,
):
    pid = tl.program_id(0)
    for i in tl.static_range(0, BLOCK_SIZE):
        idx = pid * BLOCK_SIZE + i
        valid = idx < n_ps
        safe_idx = tl.where(valid, idx, 0)
        pk = tl.load(ps_partkey_ptr + safe_idx)
        sk = tl.load(ps_suppkey_ptr + safe_idx)
        h = pk * 1000003
        h = h ^ sk
        h = h * 2654435761
        h = h ^ (h >> 16)
        slot = h & table_mask
        done = tl.where(valid, 0, 1)
        for _p in tl.static_range(0, MAX_PROBES):
            do_try = done == 0
            try_slot = tl.where(do_try, slot, 0)
            old = tl.atomic_cas(ht_idx_ptr + try_slot, -1, idx)
            inserted = do_try & (old == -1)
            tl.store(ht_partkey_ptr + try_slot, pk, mask=inserted)
            tl.store(ht_suppkey_ptr + try_slot, sk, mask=inserted)
            existing_pk = tl.load(ht_partkey_ptr + try_slot, mask=do_try, other=0)
            existing_sk = tl.load(ht_suppkey_ptr + try_slot, mask=do_try, other=0)
            already = do_try & (old != -1) & (existing_pk == pk) & (existing_sk == sk)
            done = tl.where(inserted | already, 1, done)
            slot = tl.where(done == 0, (slot + 1) & table_mask, slot)


@triton.jit
def _probe_accum_kernel(
    l_partkey_ptr,
    l_suppkey_ptr,
    l_quantity_ptr,
    ht_partkey_ptr,
    ht_suppkey_ptr,
    ht_idx_ptr,
    sum_qty_ptr,
    n_li,
    table_mask,
    BLOCK_SIZE: tl.constexpr,
    MAX_PROBES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_li
    safe_offs = tl.where(valid, offs, 0)
    pk = tl.load(l_partkey_ptr + safe_offs, mask=valid, other=0)
    sk = tl.load(l_suppkey_ptr + safe_offs, mask=valid, other=0)
    qty = tl.load(l_quantity_ptr + safe_offs, mask=valid, other=0.0)
    h = pk * 1000003
    h = h ^ sk
    h = h * 2654435761
    h = h ^ (h >> 16)
    slot = h & table_mask
    done = tl.where(valid, 0, 1)
    for _p in tl.static_range(0, MAX_PROBES):
        active = done == 0
        cur_idx = tl.load(ht_idx_ptr + slot, mask=active, other=-1)
        empty = active & (cur_idx == -1)
        # empty slot: no match, stop probing
        done = tl.where(empty, 1, done)
        try_match = active & (cur_idx != -1)
        h_pk = tl.load(ht_partkey_ptr + slot, mask=try_match, other=0)
        h_sk = tl.load(ht_suppkey_ptr + slot, mask=try_match, other=0)
        matched = try_match & (h_pk == pk) & (h_sk == sk)
        # accumulate on match
        tl.atomic_add(sum_qty_ptr + cur_idx, qty, mask=matched)
        done = tl.where(matched, 1, done)
        slot = tl.where(done == 0, (slot + 1) & table_mask, slot)


@triton.jit
def _filter_ps_kernel(
    ps_availqty_ptr,
    sum_qty_ptr,
    ps_suppkey_ptr,
    qual_supp_ptr,
    n_ps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps
    availqty_i = tl.load(ps_availqty_ptr + offs, mask=mask, other=0)
    availqty = availqty_i.to(tl.float64)
    sum_qty = tl.load(sum_qty_ptr + offs, mask=mask, other=0.0)
    suppkey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=-1)
    keep = mask & (sum_qty > 0.0) & (availqty > 0.5 * sum_qty)
    out = tl.where(keep, suppkey, -1)
    tl.store(qual_supp_ptr + offs, out, mask=mask)


@triton.jit
def _build_supp_set_kernel(
    qual_supp_ptr,
    set_keys_ptr,
    set_occupied_ptr,
    n_qual,
    set_mask,
    BLOCK_SIZE: tl.constexpr,
    MAX_PROBES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_qual
    safe_offs = tl.where(valid, offs, 0)
    sk = tl.load(qual_supp_ptr + safe_offs, mask=valid, other=-1)
    active0 = valid & (sk != -1)
    h = sk * 2654435761
    h = h ^ (h >> 16)
    slot = h & set_mask
    done = tl.where(active0, 0, 1)
    for _p in tl.static_range(0, MAX_PROBES):
        do_try = done == 0
        try_slot = tl.where(do_try, slot, 0)
        old = tl.atomic_cas(set_occupied_ptr + try_slot, 0, 1)
        inserted = do_try & (old == 0)
        tl.store(set_keys_ptr + try_slot, sk, mask=inserted)
        existing = tl.load(set_keys_ptr + try_slot, mask=do_try, other=0)
        already = do_try & (old != 0) & (existing == sk)
        done = tl.where(inserted | already, 1, done)
        slot = tl.where(done == 0, (slot + 1) & set_mask, slot)


@triton.jit
def _probe_supp_kernel(
    s_suppkey_ptr,
    s_row_idx_ptr,
    set_keys_ptr,
    set_occupied_ptr,
    out_idx_ptr,
    out_count_ptr,
    n_supp,
    set_mask,
    BLOCK_SIZE: tl.constexpr,
    MAX_PROBES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_supp
    safe_offs = tl.where(valid, offs, 0)
    sk = tl.load(s_suppkey_ptr + safe_offs, mask=valid, other=0)
    row = tl.load(s_row_idx_ptr + safe_offs, mask=valid, other=0)
    h = sk * 2654435761
    h = h ^ (h >> 16)
    slot = h & set_mask
    done = tl.where(valid, 0, 1)
    found = tl.zeros_like(slot)
    for _p in tl.static_range(0, MAX_PROBES):
        active = done == 0
        occ = tl.load(set_occupied_ptr + slot, mask=active, other=0)
        empty = active & (occ == 0)
        done = tl.where(empty, 1, done)
        try_match = active & (occ != 0)
        existing = tl.load(set_keys_ptr + slot, mask=try_match, other=0)
        matched = try_match & (existing == sk)
        found = tl.where(matched, 1, found)
        done = tl.where(matched, 1, done)
        slot = tl.where(done == 0, (slot + 1) & set_mask, slot)
    # Each lane that found a match writes its row index to a compacted output
    # using a single scalar atomic_add per lane (one at a time via atomic).
    is_hit = found == 1
    # compute prefix to claim positions: use atomic per-lane
    # Triton has no warp-prefix here easily; do per-lane atomic_add(1).
    one = tl.full(slot.shape, 1, tl.int64)
    # atomic_add returns previous value. Mask ensures only hits increment.
    pos = tl.atomic_add(out_count_ptr, one, mask=is_hit)
    tl.store(out_idx_ptr + pos, row, mask=is_hit)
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


def _query_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
) -> torch.Tensor:
    """
    Triton hot path for TPC-H Q20.

    Pipeline (all on GPU, vectorized Triton kernels):
      1. Build open-addressed hash table over (ps_partkey, ps_suppkey) -> ps_row_idx.
      2. Probe filtered lineitem; atomically accumulate l_quantity into sum_qty[ps_row_idx].
      3. Filter partsupp rows: ps_availqty > 0.5 * sum_qty AND sum_qty > 0.
      4. Build open-addressed set of qualifying ps_suppkey.
      5. Probe supplier set; emit s_row_idx for matches into a compacted output.

    Faster than the reference torch plan because it avoids the 2D unique/sort over
    the union of partsupp+lineitem (~60M rows) and runs joins+aggregate in a few
    fused passes that are memory-bound on H100 HBM3.
    """
    device = l_partkey.device
    n_ps = ps_partkey.numel()
    n_li = l_partkey.numel()
    n_supp = s_suppkey.numel()

    if n_ps == 0 or n_supp == 0:
        return torch.empty(0, dtype=torch.int64, device=device)

    ht_size = _next_pow2(max(16, n_ps * 2))
    ht_mask = ht_size - 1
    ht_partkey = torch.empty(ht_size, dtype=torch.int64, device=device)
    ht_suppkey = torch.empty(ht_size, dtype=torch.int64, device=device)
    ht_idx = torch.full((ht_size,), -1, dtype=torch.int64, device=device)

    BLOCK_BUILD = 256
    MAX_PROBES = 64
    grid_ps = (triton.cdiv(n_ps, BLOCK_BUILD),)
    _K._build_ht_kernel[grid_ps](
        ps_partkey, ps_suppkey,
        ht_partkey, ht_suppkey, ht_idx,
        n_ps,
        ht_mask,
        BLOCK_SIZE=BLOCK_BUILD,
        MAX_PROBES=MAX_PROBES,
    )

    sum_qty = torch.zeros(n_ps, dtype=torch.float64, device=device)
    if n_li > 0:
        BLOCK_PROBE = 1024
        grid_li = (triton.cdiv(n_li, BLOCK_PROBE),)
        _K._probe_accum_kernel[grid_li](
            l_partkey, l_suppkey, l_quantity,
            ht_partkey, ht_suppkey, ht_idx,
            sum_qty,
            n_li,
            ht_mask,
            BLOCK_SIZE=BLOCK_PROBE,
            MAX_PROBES=MAX_PROBES,
        )

    qual_supp = torch.empty(n_ps, dtype=torch.int64, device=device)
    BLOCK_F = 1024
    grid_f = (triton.cdiv(n_ps, BLOCK_F),)
    _K._filter_ps_kernel[grid_f](
        ps_availqty, sum_qty, ps_suppkey,
        qual_supp,
        n_ps,
        BLOCK_SIZE=BLOCK_F,
    )

    set_size = _next_pow2(max(16, n_ps * 2))
    set_mask = set_size - 1
    set_keys = torch.empty(set_size, dtype=torch.int64, device=device)
    set_occupied = torch.zeros(set_size, dtype=torch.int32, device=device)

    BLOCK_SET = 1024
    grid_q = (triton.cdiv(n_ps, BLOCK_SET),)
    _K._build_supp_set_kernel[grid_q](
        qual_supp,
        set_keys, set_occupied,
        n_ps,
        set_mask,
        BLOCK_SIZE=BLOCK_SET,
        MAX_PROBES=MAX_PROBES,
    )

    out_idx = torch.empty(n_supp, dtype=torch.int64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    BLOCK_S = 1024
    grid_s = (triton.cdiv(n_supp, BLOCK_S),)
    _K._probe_supp_kernel[grid_s](
        s_suppkey, s_row_idx,
        set_keys, set_occupied,
        out_idx, out_count,
        n_supp,
        set_mask,
        BLOCK_SIZE=BLOCK_S,
        MAX_PROBES=MAX_PROBES,
    )

    n_out = int(out_count.item())
    return out_idx[:n_out]


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT s_name, s_address FROM supplier, nation WHERE s_suppkey IN (
            SELECT ps_suppkey FROM partsupp WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (SELECT 0.5 * sum(l_quantity) FROM lineitem
                               WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                               AND l_shipdate >= DATE '1994-01-01'
                               AND l_shipdate <  DATE '1995-01-01'))
          AND s_nationkey = n_nationkey AND n_name = 'CANADA'
          ORDER BY s_name;
    Description: TPC-H Q20 — finds suppliers in a specific nation who have excess inventory
                 of parts whose name starts with a given prefix during a date range.
    Params:
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%').
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    supplier_in_nation = supplier_in_nation.reset_index(drop=True)
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
    )

    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
