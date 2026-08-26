"""
Optimized Triton implementation of TPC‑H Q20.

SQL:
SELECT s_name, s_address
FROM supplier, nation
WHERE s_suppkey IN (
    SELECT ps_suppkey
    FROM partsupp
    WHERE ps_partkey IN (
        SELECT p_partkey
        FROM part
        WHERE p_name LIKE 'forest%')
      AND ps_availqty > (
          SELECT 0.5 * sum(l_quantity)
          FROM lineitem
          WHERE l_partkey = ps_partkey
            AND l_suppkey = ps_suppkey
            AND l_shipdate >= DATE '1994-01-01'
            AND l_shipdate <  DATE '1995-01-01'))
  AND s_nationkey = n_nationkey
  AND n_name = 'CANADA'
ORDER BY s_name;
Description:
- cuDF handles string predicates, small joins and final ordering.
- The heavy scan over `lineitem` plus the grouped sum is performed by two
  fused Triton kernels:
    1. `agg_lineitem_kernel` builds a hash‑map (key = (partkey<<32)|suppkey)
       of `sum(l_quantity)` for rows within the shipdate range.
    2. `eval_partsupp_kernel` probes that hash‑map for each partsupp row,
       applies the `ps_availqty > 0.5 * sum_qty` filter and writes qualifying
       supplier keys to a compact output buffer.
  This eliminates multiple passes (filter → unique → scatter_add) and greatly
  reduces HBM traffic.
Params: name_prefix, nation_name, shipdate_lo, shipdate_hi (same defaults as reference).
"""

import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd

# -------------------------------------------------------------------------
# Triton kernels (written to a temporary file at import time)
# -------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# --------------------------------------------------------------
# Kernel 1: aggregate lineitem quantities into a hash map.
# --------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_rows"],
    reset_to_zero=["hash_sum_ptr"],
)
@triton.jit
def agg_lineitem_kernel(
    part_ptr,                 # int64 *
    supp_ptr,                 # int64 *
    qty_ptr,                  # float64 *
    shipdate_ptr,             # int32 *
    date_lo, date_hi,         # int32 scalars
    hashmap_key_ptr,          # int64 *  (size = hashmap_size)
    hashmap_sum_ptr,          # float64 *
    hashmap_mask,             # int64 scalar = hashmap_size-1
    n_rows,                   # int64 scalar
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows

    # Load shipdate and apply range filter
    ship = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    keep = mask & (ship >= date_lo) & (ship < date_hi)
    if not tl.any(keep):
        return

    part = tl.load(part_ptr + offs, mask=keep, other=0)
    supp = tl.load(supp_ptr + offs, mask=keep, other=0)
    qty = tl.load(qty_ptr + offs, mask=keep, other=0.0)

    # 64‑bit composite key: (part << 32) | supp   (both fit in 32 bits)
    key = (tl.cast(part, tl.uint64) << 32) | tl.cast(supp, tl.uint64)

    # Simple multiplicative hash, reduced to power‑of‑two table size
    h = tl.cast(key * 0x9e3779b97f4a7c15, tl.uint64) & hashmap_mask

    # Linear probing (max 32 probes, enough for load factor < 0.5)
    for _ in range(32):
        cur_key = tl.load(hashmap_key_ptr + h, mask=True, other=0)
        empty = cur_key == 0
        match = cur_key == key

        # Try to insert when slot empty
        if tl.any(empty):
            # atomic_cas returns the old value; if it's still 0 we succeeded
            prev = tl.atomic_cas(hashmap_key_ptr + h, 0, key)
            cur_key = tl.load(hashmap_key_ptr + h, mask=True, other=0)
            match = cur_key == key
            empty = cur_key == 0  # recompute after CAS

        # Add quantity when we have a matching key
        if tl.any(match):
            tl.atomic_add(hashmap_sum_ptr + h, qty, mask=match)
            break  # done with this lane

        # Continue probing
        h = (h + 1) & hashmap_mask

# --------------------------------------------------------------
# Kernel 2: evaluate partsupp rows against the hash map and
# generate a compact list of qualifying supplier keys.
# --------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_ps"],
    reset_to_zero=["out_cnt_ptr"],
)
@triton.jit
def eval_partsupp_kernel(
    ps_part_ptr,               # int64 *
    ps_supp_ptr,               # int64 *
    ps_avail_ptr,              # int64 *
    hashmap_key_ptr,           # int64 *
    hashmap_sum_ptr,           # float64 *
    hashmap_mask,              # int64 scalar
    out_supp_ptr,              # int64 *
    out_cnt_ptr,               # int32 *
    n_ps,                      # int64 scalar
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps

    part = tl.load(ps_part_ptr + offs, mask=mask, other=0)
    supp = tl.load(ps_supp_ptr + offs, mask=mask, other=0)
    avail = tl.load(ps_avail_ptr + offs, mask=mask, other=0)

    key = (tl.cast(part, tl.uint64) << 32) | tl.cast(supp, tl.uint64)
    h = tl.cast(key * 0x9e3779b97f4a7c15, tl.uint64) & hashmap_mask

    # Probe hash map for sum_qty (default 0.0)
    sum_qty = tl.full([1], 0.0, dtype=tl.float64)[0]
    for _ in range(32):
        cur_key = tl.load(hashmap_key_ptr + h, mask=True, other=0)
        match = cur_key == key
        empty = cur_key == 0

        # If we find the key, load its sum
        if tl.any(match):
            sum_qty = tl.load(hashmap_sum_ptr + h, mask=match, other=0.0)
            break
        # If we hit an empty slot, the key does not exist → sum stays 0
        if tl.any(empty):
            break
        h = (h + 1) & hashmap_mask

    # Apply partsupp predicate
    keep = mask & (sum_qty > 0.0) & (tl.cast(avail, tl.float64) > 0.5 * sum_qty)

    # Write qualifying supplier keys to output buffer (compact)
    pos = tl.atomic_add(out_cnt_ptr, 1, mask=keep)
    tl.store(out_supp_ptr + pos, supp, mask=keep)
'''

def _load_kernels():
    """Write the `_KERNEL_SOURCE` string to a temporary .py file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()  # holds agg_lineitem_kernel & eval_partsupp_kernel


def _query_core(
    # lineitem tensors (full table, not pre‑filtered)
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    # partsupp tensors (already filtered on part key)
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    # supplier tensors (already filtered on nation)
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
    # date bounds (int32 epoch days)
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Core GPU pipeline:
    1. Build a hash table of sum(l_quantity) per (partkey, suppkey) for the
       shipdate window.
    2. Scan partsupp, compare ps_availqty against 0.5 * sum_qty and emit
       qualifying supplier keys.
    3. Use torch.isin to keep supplier rows whose keys appear in the
       qualifying set.
    Returns a 1‑D int64 tensor of row indices into the filtered supplier table.
    """
    device = l_partkey.device
    n_rows = l_partkey.numel()
    n_ps = ps_partkey.numel()

    # --------------------------------------------------------------
    # 1) Hash‑map for lineitem aggregation
    # --------------------------------------------------------------
    # Choose power‑of‑two hash table size. 1<<24 ≈ 16.8 M entries → ~256 MiB.
    hashmap_pow2 = 24
    hashmap_size = 1 << hashmap_pow2
    hashmap_mask = hashmap_size - 1

    hashmap_keys = torch.zeros(hashmap_size, dtype=torch.int64, device=device)
    hashmap_sums = torch.zeros(hashmap_size, dtype=torch.float64, device=device)

    grid_agg = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K.agg_lineitem_kernel[grid_agg](
        l_partkey,
        l_suppkey,
        l_quantity,
        l_shipdate_days,
        shipdate_lo_days,
        shipdate_hi_days,
        hashmap_keys,
        hashmap_sums,
        hashmap_mask,
        n_rows,
    )

    # --------------------------------------------------------------
    # 2) Evaluate partsupp against the hash‑map
    # --------------------------------------------------------------
    out_supp_buf = torch.empty(n_ps, dtype=torch.int64, device=device)
    out_cnt = torch.zeros(1, dtype=torch.int32, device=device)  # number of qualifying rows

    grid_ps = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE"]),)
    _K.eval_partsupp_kernel[grid_ps](
        ps_partkey,
        ps_suppkey,
        ps_availqty,
        hashmap_keys,
        hashmap_sums,
        hashmap_mask,
        out_supp_buf,
        out_cnt,
        n_ps,
    )
    # Slice buffer to actual length
    qualifying_supp = out_supp_buf[: out_cnt.item()]

    # --------------------------------------------------------------
    # 3) Filter supplier rows
    # --------------------------------------------------------------
    unique_qual = torch.unique(qualifying_supp)
    supp_mask = torch.isin(s_suppkey, unique_qual)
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
            SELECT p_partkey FROM part WHERE p_name LIKE '<name_prefix>%')
          AND ps_availqty > (
              SELECT 0.5 * sum(l_quantity) FROM lineitem
              WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
                AND l_shipdate >= DATE '<shipdate_lo>'
                AND l_shipdate <  DATE '<shipdate_hi>'))
      AND s_nationkey = n_nationkey
      AND n_name = '<nation_name>'
    ORDER BY s_name;
    Description:
      - cuDF handles string prefix, nation filter and final ordering.
      - The heavyweight scan/aggregation over `lineitem` is processed by
        fused Triton kernels defined in `_KERNEL_SOURCE`.
    Params:
      name_prefix: part name prefix for the LIKE predicate.
      nation_name: nation used to filter suppliers.
      shipdate_lo/hi: inclusive/exclusive bounds for l_shipdate.
    Returns:
      cudf.DataFrame with columns ['s_name', 's_address'] sorted by s_name.
    """
    # ------------------------------------------------------------------
    # 0) Resolve date bounds (epoch days, int32)
    # ------------------------------------------------------------------
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # ------------------------------------------------------------------
    # 1) Filter part by name prefix
    # ------------------------------------------------------------------
    df_part = tables["part"]
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # ------------------------------------------------------------------
    # 2) Join partsupp with filtered part keys
    # ------------------------------------------------------------------
    df_partsupp = tables["partsupp"]
    filtered_partsupp = df_partsupp.merge(
        filtered_part,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # ------------------------------------------------------------------
    # 3) Filter supplier by nation
    # ------------------------------------------------------------------
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 4) Convert relevant columns to GPU tensors (torch)
    # ------------------------------------------------------------------
    # lineitem (full table – filtering inside Triton)
    df_lineitem = tables["lineitem"]
    l_partkey_t = torch.as_tensor(
        df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64
    )
    l_suppkey_t = torch.as_tensor(
        df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64
    )
    l_quantity_t = torch.as_tensor(
        df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64
    )
    l_shipdate_days_t = torch.as_tensor(
        (df_lineitem["l_shipdate"].astype("int64") // 86400)
        .astype("int32")
        .to_cupy(),
        dtype=torch.int32,
    )

    # partsupp (already filtered on part key)
    ps_partkey_t = torch.as_tensor(
        filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64
    )
    ps_suppkey_t = torch.as_tensor(
        filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64
    )
    ps_availqty_t = torch.as_tensor(
        filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64
    )

    # supplier (already filtered on nation)
    s_suppkey_t = torch.as_tensor(
        supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64
    )
    s_row_idx_t = torch.arange(len(supplier_in_nation), dtype=torch.int64, device=s_suppkey_t.device)

    # ------------------------------------------------------------------
    # 5) Execute fused GPU pipeline
    # ------------------------------------------------------------------
    selected_idx_t = _query_core(
        l_partkey_t,
        l_suppkey_t,
        l_quantity_t,
        l_shipdate_days_t,
        ps_partkey_t,
        ps_suppkey_t,
        ps_availqty_t,
        s_suppkey_t,
        s_row_idx_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # ------------------------------------------------------------------
    # 6) Gather final rows and materialize result
    # ------------------------------------------------------------------
    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[
        selected_idx_cudf.to_pandas().tolist()
    ][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
