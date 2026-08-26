import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd

# ----------------------------------------------------------------------
# Triton kernels (written to a temporary file and imported)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# --------------------------------------------------------------
# Kernel 1: build hash table of sum(l_quantity) grouped by
# (l_partkey, l_suppkey) using linear probing.
# --------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
)
@triton.jit
def _agg_kernel(
    part_ptr,               # int64 *
    supp_ptr,               # int64 *
    qty_ptr,                # float64 *
    n_elements,             # int
    key_table_ptr,          # int64 *
    val_table_ptr,          # float64 *
    table_mask,             # int64
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load input columns (masked)
    part = tl.load(part_ptr + offs, mask=mask, other=0)
    supp = tl.load(supp_ptr + offs, mask=mask, other=0)
    qty  = tl.load(qty_ptr  + offs, mask=mask, other=0.0)

    # Compose 64‑bit key: (part << 32) | supp
    key = (tl.cast(part, tl.uint64) << 32) | tl.cast(supp, tl.uint64)

    # Initial hash index
    idx = tl.cast(key & tl.cast(table_mask, tl.uint64), tl.int64)

    # Linear probing (max 8 attempts, enough for low load factor)
    MAX_PROBES = 8
    done = tl.full([BLOCK_SIZE], False, dtype=tl.int1)

    for _ in range(MAX_PROBES):
        cur_key = tl.load(key_table_ptr + idx, mask=~done, other=0)
        empty   = (cur_key == 0) & (~done)

        # Insert on empty slot
        old = tl.atomic_cas(key_table_ptr + idx, 0, tl.cast(key, tl.int64))
        inserted = (old == 0) & empty

        # Slot already contains the key
        matched = (cur_key == tl.cast(key, tl.int64)) & (~done)

        # Add quantity to the accumulator
        add_qty = tl.where(inserted | matched, qty, 0.0)
        tl.atomic_add(val_table_ptr + idx, add_qty)

        # Mark lanes that are finished
        finished = inserted | matched
        done = done | finished

        # Advance index for unfinished lanes
        idx = tl.where(done, idx, (idx + 1) & table_mask)

# --------------------------------------------------------------
# Kernel 2: lookup summed quantity for each partsupp row and
# compute the qualification mask.
# --------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_ps"],
)
@triton.jit
def _lookup_kernel(
    ps_part_ptr,            # int64 *
    ps_supp_ptr,            # int64 *
    ps_avail_ptr,           # int64 *
    n_ps,                   # int
    key_table_ptr,          # int64 *
    val_table_ptr,          # float64 *
    table_mask,             # int64
    out_sum_ptr,            # float64 *
    out_mask_ptr,           # int1 *
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps

    part = tl.load(ps_part_ptr + offs, mask=mask, other=0)
    supp = tl.load(ps_supp_ptr + offs, mask=mask, other=0)
    avail = tl.load(ps_avail_ptr + offs, mask=mask, other=0)

    key = (tl.cast(part, tl.uint64) << 32) | tl.cast(supp, tl.uint64)
    idx = tl.cast(key & tl.cast(table_mask, tl.uint64), tl.int64)

    # Probe up to MAX_PROBES
    MAX_PROBES = 8
    sum_val = tl.full([BLOCK_SIZE], 0.0, dtype=tl.float64)
    found = tl.full([BLOCK_SIZE], False, dtype=tl.int1)

    for _ in range(MAX_PROBES):
        cur_key = tl.load(key_table_ptr + idx, mask=~found, other=0)
        match = (cur_key == tl.cast(key, tl.int64)) & (~found)
        val = tl.load(val_table_ptr + idx, mask=match, other=0.0)
        sum_val = tl.where(match, val, sum_val)
        found = found | match
        idx = tl.where(found, idx, (idx + 1) & table_mask)

    # Qualification: avail > 0.5 * sum && sum > 0
    qualifies = (tl.cast(avail, tl.float64) > 0.5 * sum_val) & (sum_val > 0.0) & mask

    tl.store(out_sum_ptr + offs, sum_val, mask=mask)
    tl.store(out_mask_ptr + offs, qualifies, mask=mask)
'''

def _load_kernels():
    """Write the Triton source to a temporary file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()   # expose kernels as _K._agg_kernel, _K._lookup_kernel

# ----------------------------------------------------------------------
# Private helper launchers
# ----------------------------------------------------------------------
def _build_hash_table(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Build a linear‑probing hash table mapping (partkey, suppkey) → sum(quantity).
    Returns (key_table, value_table, table_mask).
    """
    device = l_partkey.device
    n_li = l_partkey.numel()
    # Table size: next power‑of‑two >= 2 * n_li (load factor ≤ 0.5)
    table_size = 1 << ((2 * n_li - 1).bit_length())
    key_table = torch.zeros(table_size, dtype=torch.int64, device=device)
    val_table = torch.zeros(table_size, dtype=torch.float64, device=device)
    table_mask = table_size - 1

    grid = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._agg_kernel[grid](
        l_partkey,
        l_suppkey,
        l_quantity,
        n_li,
        key_table,
        val_table,
        table_mask,
    )
    return key_table, val_table, table_mask

def _lookup_and_mask(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    key_table: torch.Tensor,
    val_table: torch.Tensor,
    table_mask: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    For each partsupp row, retrieve the summed quantity from the hash table
    and produce a boolean mask indicating qualification.
    Returns (sum_per_ps, mask_tensor).
    """
    device = ps_partkey.device
    n_ps = ps_partkey.numel()
    sum_out = torch.empty(n_ps, dtype=torch.float64, device=device)
    mask_out = torch.empty(n_ps, dtype=torch.bool, device=device)

    grid = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE"]),)
    _K._lookup_kernel[grid](
        ps_partkey,
        ps_suppkey,
        ps_availqty,
        n_ps,
        key_table,
        val_table,
        table_mask,
        sum_out,
        mask_out,
    )
    return sum_out, mask_out

# ----------------------------------------------------------------------
# Public core function (signature fixed)
# ----------------------------------------------------------------------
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
    Triton‑fused implementation of TPC‑H Q20's aggregation and filter step.

    Steps:
      1️⃣  Build a hash table of sum(l_quantity) grouped by (l_partkey, l_suppkey).
      2️⃣  For each partsupp row, look up the aggregated sum, apply the
          `ps_availqty > 0.5 * sum_qty` predicate, and produce a mask.
      3️⃣  Propagate that mask to the supplier side via `torch.isin`,
          returning the row indices of qualifying suppliers.

    This replaces the multi‑kernel Torch version with two fused Triton kernels,
    dramatically reducing global memory traffic (two passes over the data instead
    of separate filter / group‑by / join passes) and improves bandwidth utilization
    on H100.
    """
    # 1️⃣ Build hash table from filtered lineitem
    key_table, val_table, table_mask = _build_hash_table(l_partkey, l_suppkey, l_quantity)

    # 2️⃣ Lookup per partsupp and compute mask
    _, ps_qual_mask = _lookup_and_mask(
        ps_partkey, ps_suppkey, ps_availqty, key_table, val_table, table_mask
    )

    # 3️⃣ Filter suppliers
    qualifying_supp = ps_suppkey[ps_qual_mask]
    unique_qual_supp = torch.unique(qualifying_supp)
    supp_mask = torch.isin(s_suppkey, unique_qual_supp)
    return s_row_idx[supp_mask]

# ----------------------------------------------------------------------
# Public API (unchanged)
# ----------------------------------------------------------------------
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
    Description: TPC‑H Q20 — finds suppliers in a specific nation who have excess
                 inventory of parts whose name starts with a given prefix during a
                 date range.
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

    # Convert date bounds to epoch days (int32)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- Part filter (name prefix) ---
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # --- partsupp filter (join with part) ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- lineitem filter (shipdate range) ---
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # --- supplier filter (nation) ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)

    # Row index for later gather
    supplier_in_nation = supplier_in_nation.reset_index(drop=True)
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Convert cuDF columns to torch tensors on the GPU
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    # Execute the fused Triton core
    selected_idx_t = _query_core(
        l_partkey_t,
        l_suppkey_t,
        l_quantity_t,
        ps_partkey_t,
        ps_suppkey_t,
        ps_availqty_t,
        s_suppkey_t,
        s_row_idx_t,
    )

    # Gather final columns from cuDF
    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[
        selected_idx_cudf.to_pandas().tolist()
    ][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
