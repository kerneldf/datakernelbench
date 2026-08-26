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
def _hash_pair(partkey, suppkey, TABLE_SIZE: tl.constexpr):
    # Mix two int64 keys into a hash slot
    h = partkey * 1000003
    h = h ^ suppkey
    h = h * 2654435761
    h = h ^ (h >> 16)
    # mod table size (power of two)
    return h & (TABLE_SIZE - 1)


@triton.jit
def _build_ht_kernel(
    ps_partkey_ptr, ps_suppkey_ptr,
    ht_partkey_ptr, ht_suppkey_ptr, ht_idx_ptr,
    n_ps, TABLE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Each row inserted with linear probing using atomic_cas on ht_idx_ptr (-1 sentinel).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps
    for i in tl.static_range(0, BLOCK_SIZE):
        idx = pid * BLOCK_SIZE + i
        if idx < n_ps:
            pk = tl.load(ps_partkey_ptr + idx)
            sk = tl.load(ps_suppkey_ptr + idx)
            slot = _hash_pair(pk, sk, TABLE_SIZE)
            done = 0
            for _probe in range(0, 64):
                if done == 0:
                    old = tl.atomic_cas(ht_idx_ptr + slot, -1, idx)
                    if old == -1:
                        tl.store(ht_partkey_ptr + slot, pk)
                        tl.store(ht_suppkey_ptr + slot, sk)
                        done = 1
                    else:
                        slot = (slot + 1) & (TABLE_SIZE - 1)


@triton.jit
def _probe_accum_kernel(
    l_partkey_ptr, l_suppkey_ptr, l_quantity_ptr,
    ht_partkey_ptr, ht_suppkey_ptr, ht_idx_ptr,
    sum_qty_ptr,
    n_li, TABLE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    for i in tl.static_range(0, BLOCK_SIZE):
        idx = pid * BLOCK_SIZE + i
        if idx < n_li:
            pk = tl.load(l_partkey_ptr + idx)
            sk = tl.load(l_suppkey_ptr + idx)
            qty = tl.load(l_quantity_ptr + idx)
            slot = _hash_pair(pk, sk, TABLE_SIZE)
            done = 0
            for _probe in range(0, 64):
                if done == 0:
                    ht_idx = tl.load(ht_idx_ptr + slot)
                    if ht_idx == -1:
                        done = 1
                    else:
                        h_pk = tl.load(ht_partkey_ptr + slot)
                        h_sk = tl.load(ht_suppkey_ptr + slot)
                        if (h_pk == pk) & (h_sk == sk):
                            tl.atomic_add(sum_qty_ptr + ht_idx, qty)
                            done = 1
                        else:
                            slot = (slot + 1) & (TABLE_SIZE - 1)


@triton.jit
def _filter_ps_kernel(
    ps_availqty_ptr, sum_qty_ptr, ps_suppkey_ptr,
    qual_supp_ptr,  # output: ps_suppkey if qualifies, else -1
    n_ps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps
    availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=0).to(tl.float64)
    sum_qty = tl.load(sum_qty_ptr + offs, mask=mask, other=0.0)
    suppkey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=-1)
    keep = mask & (sum_qty > 0.0) & (availqty > 0.5 * sum_qty)
    out = tl.where(keep, suppkey, -1)
    tl.store(qual_supp_ptr + offs, out, mask=mask)


@triton.jit
def _build_supp_set_kernel(
    qual_supp_ptr,
    set_keys_ptr, set_occupied_ptr,
    n_qual, SET_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    for i in tl.static_range(0, BLOCK_SIZE):
        idx = pid * BLOCK_SIZE + i
        if idx < n_qual:
            sk = tl.load(qual_supp_ptr + idx)
            if sk != -1:
                # hash
                h = sk * 2654435761
                h = h ^ (h >> 16)
                slot = h & (SET_SIZE - 1)
                done = 0
                for _probe in range(0, 64):
                    if done == 0:
                        old = tl.atomic_cas(set_occupied_ptr + slot, 0, 1)
                        if old == 0:
                            tl.store(set_keys_ptr + slot, sk)
                            done = 1
                        else:
                            existing = tl.load(set_keys_ptr + slot)
                            if existing == sk:
                                done = 1
                            else:
                                slot = (slot + 1) & (SET_SIZE - 1)


@triton.jit
def _probe_supp_kernel(
    s_suppkey_ptr, s_row_idx_ptr,
    set_keys_ptr, set_occupied_ptr,
    out_idx_ptr, out_count_ptr,
    n_supp, SET_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    for i in tl.static_range(0, BLOCK_SIZE):
        idx = pid * BLOCK_SIZE + i
        if idx < n_supp:
            sk = tl.load(s_suppkey_ptr + idx)
            row = tl.load(s_row_idx_ptr + idx)
            h = sk * 2654435761
            h = h ^ (h >> 16)
            slot = h & (SET_SIZE - 1)
            found = 0
            done = 0
            for _probe in range(0, 64):
                if done == 0:
                    occ = tl.load(set_occupied_ptr + slot)
                    if occ == 0:
                        done = 1
                    else:
                        existing = tl.load(set_keys_ptr + slot)
                        if existing == sk:
                            found = 1
                            done = 1
                        else:
                            slot = (slot + 1) & (SET_SIZE - 1)
            if found == 1:
                pos = tl.atomic_add(out_count_ptr, 1)
                tl.store(out_idx_ptr + pos, row)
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

    Pipeline (all on GPU, fused HT operations):
      1. Build open-addressed hash table over partsupp (ps_partkey, ps_suppkey) -> ps_row_idx.
      2. Probe lineitem rows; atomically accumulate l_quantity into sum_qty[ps_row_idx].
      3. Filter partsupp rows where ps_availqty > 0.5 * sum_qty (and sum_qty > 0).
      4. Build open-addressed set of qualifying ps_suppkey values.
      5. Probe supplier; emit s_row_idx for matches.

    Compared to the reference (which builds 2D unique pairs over the union of partsupp+lineitem,
    then scatter_add and isin), this avoids the large intermediate sort/unique on ~60M rows
    and runs the join+aggregate in a single fused pass.
    """
    device = l_partkey.device
    n_ps = ps_partkey.numel()
    n_li = l_partkey.numel()
    n_supp = s_suppkey.numel()

    if n_ps == 0 or n_supp == 0:
        return torch.empty(0, dtype=torch.int64, device=device)

    # ---- Build PS hash table ----
    ht_size = _next_pow2(max(16, n_ps * 2))
    ht_partkey = torch.empty(ht_size, dtype=torch.int64, device=device)
    ht_suppkey = torch.empty(ht_size, dtype=torch.int64, device=device)
    ht_idx = torch.full((ht_size,), -1, dtype=torch.int64, device=device)

    BLOCK = 256
    grid_ps = (triton.cdiv(n_ps, BLOCK),)
    _K._build_ht_kernel[grid_ps](
        ps_partkey, ps_suppkey,
        ht_partkey, ht_suppkey, ht_idx,
        n_ps, ht_size, BLOCK,
    )

    # ---- Probe lineitem and accumulate ----
    sum_qty = torch.zeros(n_ps, dtype=torch.float64, device=device)
    if n_li > 0:
        grid_li = (triton.cdiv(n_li, BLOCK),)
        _K._probe_accum_kernel[grid_li](
            l_partkey, l_suppkey, l_quantity,
            ht_partkey, ht_suppkey, ht_idx,
            sum_qty,
            n_li, ht_size, BLOCK,
        )

    # ---- Filter PS rows ----
    qual_supp = torch.empty(n_ps, dtype=torch.int64, device=device)
    BLOCK_F = 1024
    grid_f = (triton.cdiv(n_ps, BLOCK_F),)
    _K._filter_ps_kernel[grid_f](
        ps_availqty, sum_qty, ps_suppkey,
        qual_supp,
        n_ps, BLOCK_F,
    )

    # ---- Build supplier set from qualifying ps_suppkey ----
    set_size = _next_pow2(max(16, n_ps * 2))
    set_keys = torch.empty(set_size, dtype=torch.int64, device=device)
    set_occupied = torch.zeros(set_size, dtype=torch.int32, device=device)

    grid_q = (triton.cdiv(n_ps, BLOCK),)
    _K._build_supp_set_kernel[grid_q](
        qual_supp,
        set_keys, set_occupied,
        n_ps, set_size, BLOCK,
    )

    # ---- Probe supplier ----
    out_idx = torch.empty(n_supp, dtype=torch.int64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    grid_s = (triton.cdiv(n_supp, BLOCK),)
    _K._probe_supp_kernel[grid_s](
        s_suppkey, s_row_idx,
        set_keys, set_occupied,
        out_idx, out_count,
        n_supp, set_size, BLOCK,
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
    s_row_idx_series = cudf.Series(cudf.core.column.arange(0, len(supplier_in_nation), dtype="int64")) if False else cudf.Series(range(len(supplier_in_nation))).astype("int64")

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
