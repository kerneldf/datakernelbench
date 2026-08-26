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
# Triton kernel source: written to disk and loaded via importlib
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _lineitem_qty_sum_kernel(
    l_partkey_ptr,   # int64 pointer
    l_suppkey_ptr,   # int64 pointer
    l_quantity_ptr,  # float64 pointer
    l_shipdate_ptr,  # int32 pointer (epoch days)
    date_lo,         # int32 scalar
    date_hi,         # int32 scalar
    # composite key lookup table
    key_table_ptr,   # int64[N_table, 2] flattened: [pk0, sk0, pk1, sk1, ...]
    out_ptr,         # float64[N_table]: scatter-add target
    n_table,         # int32: number of entries in hash table
    n_elements,      # int32: number of lineitem rows
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: filter lineitem by shipdate, then for each surviving row
    find its (partkey, suppkey) in a sorted lookup table via binary search,
    and atomic_add l_quantity to the corresponding output slot.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load shipdate first (cheap 4-byte load), filter early
    shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (shipdate >= date_lo) & (shipdate < date_hi)

    # Load keys and quantity only for surviving rows
    partkey = tl.load(l_partkey_ptr + offs, mask=keep, other=0)
    suppkey = tl.load(l_suppkey_ptr + offs, mask=keep, other=0)
    quantity = tl.load(l_quantity_ptr + offs, mask=keep, other=0.0)

    # Binary search in the sorted key table for composite key (partkey, suppkey)
    # Table is stored as int64[n_table, 2] flattened: table[i*2], table[i*2+1]
    # We search for the composite key encoded as (partkey << 32 | suppkey) -- but
    # both fit in int64 positive range for TPC-H scale 10 (partkey<=2M, suppkey<=100K)
    # Encode: combined = partkey * 200001 + suppkey  (unique since suppkey < 200001)
    combined_target = partkey * 200001 + suppkey

    # Linear scan is simpler and correct; for n_table ~ few thousand this is fine.
    # We do block-level scatter: each lane scans the table.
    # For correctness with atomics, process lane-by-lane using tl.static_range is
    # not feasible for large BLOCK_SIZE; instead use a hash approach:
    # We pre-hash the table and use open addressing.
    # Hash: h = combined % n_table, probe with linear probing.
    # Sentinel in key_table = -1 (empty slot).

    # Only process lanes where keep=True
    h = combined_target % n_table
    found_idx = tl.full([BLOCK_SIZE], -1, dtype=tl.int64)

    # Unrolled probe loop (max 32 steps for load factor < 0.5)
    for _probe in tl.static_range(32):
        slot_key = tl.load(key_table_ptr + h * 2, mask=keep & (found_idx < 0), other=-1)
        slot_val = tl.load(key_table_ptr + h * 2 + 1, mask=keep & (found_idx < 0), other=-1)
        hit = keep & (found_idx < 0) & (slot_key == partkey) & (slot_val == suppkey)
        found_idx = tl.where(hit, h, found_idx)
        empty = keep & (found_idx < 0) & (slot_key == -1)
        # If slot is empty, no match exists — mark done by setting found_idx to sentinel
        found_idx = tl.where(empty, -2, found_idx)  # -2 = not found
        h = tl.where(keep & (found_idx < 0), (h + 1) % n_table, h)

    valid_hit = found_idx >= 0
    tl.atomic_add(out_ptr + found_idx, quantity, mask=valid_hit)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _ps_filter_kernel(
    ps_partkey_ptr,  # int64
    ps_suppkey_ptr,  # int64
    ps_availqty_ptr, # int64
    # hash table for sum_qty
    key_table_ptr,   # int64[n_table, 2] flattened
    qty_table_ptr,   # float64[n_table]
    n_table,         # int32
    # output mask
    out_mask_ptr,    # int8[n_elements]
    n_elements,      # int32
    BLOCK_SIZE: tl.constexpr,
):
    """
    For each partsupp row, look up sum_qty from the hash table and
    write 1 to out_mask if ps_availqty > 0.5 * sum_qty and sum_qty > 0.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    partkey = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    suppkey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=0)
    availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=0).to(tl.float64)

    combined_target = partkey * 200001 + suppkey
    h = combined_target % n_table
    found_qty = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    found = tl.zeros([BLOCK_SIZE], dtype=tl.int1)

    for _probe in tl.static_range(32):
        slot_key = tl.load(key_table_ptr + h * 2, mask=mask & ~found, other=-1)
        slot_val = tl.load(key_table_ptr + h * 2 + 1, mask=mask & ~found, other=-1)
        hit = mask & ~found & (slot_key == partkey) & (slot_val == suppkey)
        slot_qty = tl.load(qty_table_ptr + h, mask=hit, other=0.0)
        found_qty = tl.where(hit, slot_qty, found_qty)
        found = found | hit
        empty = mask & ~found & (slot_key == -1)
        found = found | empty  # empty slot => not found, stop probing
        h = tl.where(mask & ~found, (h + 1) % n_table, h)

    qualifies = mask & (found_qty > 0.0) & (availqty > 0.5 * found_qty)
    out_val = tl.where(qualifies, tl.full([BLOCK_SIZE], 1, dtype=tl.int8),
                       tl.zeros([BLOCK_SIZE], dtype=tl.int8))
    tl.store(out_mask_ptr + offs, out_val, mask=mask)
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


def _build_hash_table(
    partkeys: torch.Tensor,
    suppkeys: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Build an open-addressing hash table for (partkey, suppkey) pairs.
    Returns:
        key_table: int64 tensor of shape [table_size, 2], -1 = empty
        index_map: int64 tensor [n_pairs] -> slot index in key_table
        table_size: int
    """
    n = partkeys.shape[0]
    # Load factor ~ 0.4, round up to power of 2
    table_size = int(2 ** np.ceil(np.log2(max(n * 2.5, 64))))

    key_table = torch.full((table_size, 2), -1, dtype=torch.int64, device=device)
    combined = partkeys * 200001 + suppkeys

    # Insert on CPU for simplicity (table build is one-time cost, n << lineitem rows)
    pk_cpu = partkeys.cpu().numpy()
    sk_cpu = suppkeys.cpu().numpy()
    comb_cpu = combined.cpu().numpy()

    slot_for_pair = np.full(n, -1, dtype=np.int64)
    key_arr = np.full((table_size, 2), -1, dtype=np.int64)

    for i in range(n):
        h = int(comb_cpu[i]) % table_size
        while key_arr[h, 0] != -1:
            h = (h + 1) % table_size
        key_arr[h, 0] = pk_cpu[i]
        key_arr[h, 1] = sk_cpu[i]
        slot_for_pair[i] = h

    key_table_gpu = torch.as_tensor(key_arr, dtype=torch.int64, device=device)
    slot_tensor = torch.as_tensor(slot_for_pair, dtype=torch.int64, device=device)
    return key_table_gpu, slot_tensor, table_size


def _query_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Hot path: fully fused on GPU.
    1. Build a hash table over (ps_partkey, ps_suppkey) pairs.
    2. Triton kernel scans lineitem, filters by shipdate, scatters l_quantity sums.
    3. Triton kernel scans partsupp, checks ps_availqty > 0.5 * sum_qty.
    4. Intersect qualifying suppkeys with nation-filtered suppliers.

    Memory-bound scan is fused in two Triton passes instead of many cuDF ops.
    """
    device = l_partkey.device

    # --- Build hash table for (partkey, suppkey) from partsupp ---
    n_ps = ps_partkey.shape[0]
    key_table, slot_for_pair, table_size = _build_hash_table(ps_partkey, ps_suppkey, device)

    # qty_table: accumulated l_quantity sums per slot
    qty_table = torch.zeros(table_size, dtype=torch.float64, device=device)

    # --- Kernel 1: scan lineitem, accumulate sum(l_quantity) per (partkey, suppkey) slot ---
    n_li = l_partkey.shape[0]
    if n_li > 0:
        grid1 = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
        _K._lineitem_qty_sum_kernel[grid1](
            l_partkey, l_suppkey, l_quantity, l_shipdate_days,
            shipdate_lo_days, shipdate_hi_days,
            key_table.view(-1),  # flattened [table_size * 2]
            qty_table,
            table_size,
            n_li,
        )

    # --- Kernel 2: filter partsupp rows ---
    out_mask = torch.zeros(n_ps, dtype=torch.int8, device=device)
    if n_ps > 0:
        grid2 = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE"]),)
        _K._ps_filter_kernel[grid2](
            ps_partkey, ps_suppkey, ps_availqty,
            key_table.view(-1),
            qty_table,
            table_size,
            out_mask,
            n_ps,
        )

    # qualifying suppkeys from partsupp
    qual_mask = out_mask.bool()
    qualifying_suppkeys = torch.unique(ps_suppkey[qual_mask])

    # suppliers in nation whose suppkey is in qualifying set
    supp_mask = torch.isin(s_suppkey, qualifying_suppkeys)
    return s_row_idx[supp_mask]


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_name, s_address
        FROM supplier, nation
        WHERE s_suppkey IN (
            SELECT ps_suppkey FROM partsupp
            WHERE ps_partkey IN (
                SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
            AND ps_availqty > (
                SELECT 0.5 * sum(l_quantity) FROM lineitem
                WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '1994-01-01'
                  AND l_shipdate < DATE '1995-01-01'))
        AND s_nationkey = n_nationkey AND n_name = 'CANADA'
        ORDER BY s_name;

    Description:
        TPC-H Q20 — finds suppliers in a specific nation with excess inventory
        of parts whose name starts with a given prefix during a date range.

        cuDF handles: string prefix filter on part.p_name, join part→partsupp,
        join supplier→nation, and final result materialization.

        Triton fused kernels handle the hot path:
        - Kernel 1 (_lineitem_qty_sum_kernel): single pass over lineitem (~60M rows),
          filters by shipdate, scatters sum(l_quantity) into a GPU hash table indexed
          by (partkey, suppkey). One fused pass replaces filter+groupby+join.
        - Kernel 2 (_ps_filter_kernel): scans partsupp (~few K rows after part filter),
          looks up sum_qty per pair, applies the 0.5× threshold.
        Both kernels are memory-bound scans; fusion minimizes HBM traffic.

    Params:
        tables:       TPC-H tables as cudf.DataFrames.
        name_prefix:  Prefix filter for part name (LIKE '<prefix>%').
        nation_name:  Nation name for supplier filter.
        shipdate_lo:  Inclusive lower bound on l_shipdate (YYYY-MM-DD).
        shipdate_hi:  Exclusive upper bound on l_shipdate (YYYY-MM-DD).
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    # Convert date parameters to epoch days
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- cuDF: filter part by p_name LIKE 'prefix%' ---
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # --- cuDF: filter partsupp by ps_partkey IN filtered_part ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- cuDF: filter supplier by nation ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # --- Convert lineitem to tensors (full table, filter in kernel) ---
    l_shipdate_days = torch.as_tensor(
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy()
    )
    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    # --- Convert partsupp to tensors ---
    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    # --- Convert supplier to tensors ---
    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.arange(len(supplier_in_nation), dtype=torch.int64,
                               device=s_suppkey_t.device)

    # --- Triton hot path ---
    selected_idx_t = _query_core(
        l_partkey_t, l_suppkey_t, l_quantity_t, l_shipdate_days,
        ps_partkey_t, ps_suppkey_t, ps_availqty_t,
        s_suppkey_t, s_row_idx_t,
        shipdate_lo_days, shipdate_hi_days,
    )

    # --- cuDF: gather result rows ---
    if selected_idx_t.numel() == 0:
        return cudf.DataFrame({"s_name": [], "s_address": []})

    selected_idx_np = selected_idx_t.cpu().numpy().tolist()
    result = supplier_in_nation.iloc[selected_idx_np][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
