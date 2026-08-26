import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _hash_slot_i64(key, table_size: tl.constexpr):
    x = key ^ (key >> 32)
    x = x ^ (x >> 16)
    return x & (table_size - 1)


@triton.jit
def _build_ps_hash_blocks_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    table_keys_ptr,
    table_vals_ptr,
    table_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    part = tl.load(ps_partkey_ptr + offs)
    supp = tl.load(ps_suppkey_ptr + offs)
    key = part * 4294967296 + supp
    slot = _hash_slot_i64(key, table_size)

    done = tl.full((BLOCK_SIZE,), 0, tl.int32)
    while tl.sum(tl.where(done == 0, 1, 0), axis=0) > 0:
        old = tl.atomic_cas(table_keys_ptr + slot, -1, key, sem="relaxed")
        placed = (old == -1) | (old == key)
        newly = (done == 0) & placed
        tl.store(table_vals_ptr + slot, offs, mask=newly)
        done = tl.where(placed, 1, done)
        slot = tl.where(placed, slot, (slot + 1) & (table_size - 1))


@triton.jit
def _build_ps_hash_tail_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    table_keys_ptr,
    table_vals_ptr,
    start_idx,
    n_tail,
    table_size: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < n_tail:
        idx = start_idx + pid
        part = tl.load(ps_partkey_ptr + idx)
        supp = tl.load(ps_suppkey_ptr + idx)
        key = part * 4294967296 + supp
        slot = _hash_slot_i64(key, table_size)

        done = tl.full((), 0, tl.int32)
        while done == 0:
            old = tl.atomic_cas(table_keys_ptr + slot, -1, key, sem="relaxed")
            placed = (old == -1) | (old == key)
            done = tl.where(placed, 1, 0)
            slot = tl.where(placed, slot, (slot + 1) & (table_size - 1))

        tl.store(table_vals_ptr + slot, idx)


@triton.jit
def _scan_lineitem_agg_kernel(
    l_partkey_ptr,
    l_suppkey_ptr,
    l_quantity_ptr,
    l_shipdate_days_ptr,
    table_keys_ptr,
    table_vals_ptr,
    sum_qty_ptr,
    n_lineitem,
    date_lo,
    date_hi,
    table_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_lineitem

    shipday = tl.load(l_shipdate_days_ptr + offs, mask=valid, other=date_hi)
    in_date = valid & (shipday >= date_lo) & (shipday < date_hi)

    part = tl.load(l_partkey_ptr + offs, mask=in_date, other=0)
    supp = tl.load(l_suppkey_ptr + offs, mask=in_date, other=0)
    key = part * 4294967296 + supp
    slot = _hash_slot_i64(key, table_size)

    active = in_date
    found_idx = tl.full((BLOCK_SIZE,), -1, tl.int64)
    probe = tl.full((), 0, tl.int32)

    while (tl.sum(tl.where(active, 1, 0), axis=0) > 0) & (probe < table_size):
        table_key = tl.load(table_keys_ptr + slot, mask=active, other=-1)
        hit = active & (table_key == key)
        empty = active & (table_key == -1)

        val = tl.load(table_vals_ptr + slot, mask=hit, other=-1)
        found_idx = tl.where(hit, val, found_idx)

        still = active & (~hit) & (~empty)
        slot = tl.where(still, (slot + 1) & (table_size - 1), slot)
        active = still
        probe += 1

    found = found_idx >= 0
    safe_idx = tl.where(found, found_idx, 0)
    qty = tl.load(l_quantity_ptr + offs, mask=found, other=0.0)
    tl.atomic_add(sum_qty_ptr + safe_idx, qty, sem="relaxed", mask=found)


@triton.jit
def _qualify_partsupp_kernel(
    ps_availqty_ptr,
    sum_qty_ptr,
    out_mask_ptr,
    n_ps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps

    avail = tl.load(ps_availqty_ptr + offs, mask=mask, other=0).to(tl.float64)
    sum_qty = tl.load(sum_qty_ptr + offs, mask=mask, other=0.0)
    keep = mask & (sum_qty > 0.0) & (avail > (0.5 * sum_qty))

    tl.store(out_mask_ptr + offs, keep, mask=mask)
'''


def _load_kernels() -> ModuleType:
    """Load Triton kernels from a real on-disk Python file as required by Triton JIT."""
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _next_power_of_2(x: int) -> int:
    """Return a power-of-two hash-table size for fast masked probing on GPU."""
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _empty_supplier_result(df_supplier: cudf.DataFrame) -> cudf.DataFrame:
    """Create an empty cuDF result with the exact SELECT column names and order."""
    return df_supplier.head(0)[["s_name", "s_address"]].reset_index(drop=True)


def _launch_q20_triton_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    GPU/Triton hot path for Q20.

    Builds a GPU hash table for filtered partsupp keys, then performs one fused Triton
    scan over lineitem: date predicate, pair lookup, and fp64 quantity aggregation are
    done in registers with only matching rows atomically accumulated.  This avoids the
    reference plan's large torch.unique/scatter pipeline and removes temporary pair
    tensors for the lineitem aggregation, which is beneficial for this memory-bound scan.
    """
    n_ps = int(ps_partkey.numel())
    device = ps_partkey.device
    if n_ps == 0:
        return torch.empty(0, dtype=torch.bool, device=device)

    table_size = _next_power_of_2(max(16, n_ps * 2))
    table_keys = torch.full((table_size,), -1, dtype=torch.int64, device=device)
    table_vals = torch.full((table_size,), -1, dtype=torch.int64, device=device)
    sum_qty = torch.zeros((n_ps,), dtype=torch.float64, device=device)

    build_block = 128
    full_blocks = n_ps // build_block
    tail_start = full_blocks * build_block
    n_tail = n_ps - tail_start

    if full_blocks > 0:
        _K._build_ps_hash_blocks_kernel[(full_blocks,)](
            ps_partkey,
            ps_suppkey,
            table_keys,
            table_vals,
            table_size,
            BLOCK_SIZE=build_block,
            num_warps=4,
        )

    if n_tail > 0:
        _K._build_ps_hash_tail_kernel[(n_tail,)](
            ps_partkey,
            ps_suppkey,
            table_keys,
            table_vals,
            tail_start,
            n_tail,
            table_size,
            num_warps=1,
        )

    n_lineitem = int(l_partkey.numel())
    if n_lineitem > 0:
        scan_block = 512
        grid_scan = (triton.cdiv(n_lineitem, scan_block),)
        _K._scan_lineitem_agg_kernel[grid_scan](
            l_partkey,
            l_suppkey,
            l_quantity,
            l_shipdate_days,
            table_keys,
            table_vals,
            sum_qty,
            n_lineitem,
            shipdate_lo_days,
            shipdate_hi_days,
            table_size,
            BLOCK_SIZE=scan_block,
            num_warps=8,
        )

    qmask = torch.empty((n_ps,), dtype=torch.bool, device=device)
    qual_block = 256
    grid_qual = (triton.cdiv(n_ps, qual_block),)
    _K._qualify_partsupp_kernel[grid_qual](
        ps_availqty,
        sum_qty,
        qmask,
        n_ps,
        BLOCK_SIZE=qual_block,
        num_warps=4,
    )
    return qmask


def _query_core(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Thin wrapper around the Triton Q20 hot path.

    All bulk lineitem filtering, hash probing, and aggregation run in Triton on the GPU;
    cuDF is intentionally kept out of this memory-bound inner aggregation.
    """
    return _launch_q20_triton_core(
        l_partkey,
        l_suppkey,
        l_quantity,
        l_shipdate_days,
        ps_partkey,
        ps_suppkey,
        ps_availqty,
        shipdate_lo_days,
        shipdate_hi_days,
    )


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
            SELECT ps_suppkey
            FROM partsupp
            WHERE ps_partkey IN (
                SELECT p_partkey
                FROM part
                WHERE p_name LIKE '<name_prefix>%')
              AND ps_availqty > (
                SELECT 0.5 * sum(l_quantity)
                FROM lineitem
                WHERE l_partkey = ps_partkey
                  AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '<shipdate_lo>'
                  AND l_shipdate <  DATE '<shipdate_hi>'))
          AND s_nationkey = n_nationkey
          AND n_name = '<nation_name>'
        ORDER BY s_name;

    Description:
        TPC-H Q20.  cuDF handles string filtering, small dimension joins, and final
        relational materialization/sort.  The expensive lineitem correlation subquery
        runs in Triton: a filtered partsupp key hash table is built on GPU, then one
        fused GPU scan applies the shipdate predicate, probes (l_partkey,l_suppkey),
        and fp64-aggregates l_quantity.  This avoids the reference Torch plan's
        large pair concatenation, torch.unique, inverse array, and scatter temporaries,
        so the memory-bound hot path performs fewer HBM passes and fewer large
        intermediate writes.

    Params:
        tables (dict[str, cudf.DataFrame]): input TPC-H tables keyed by table name.
        name_prefix (str): prefix filter for p_name, equivalent to LIKE '<prefix>%'.
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound on l_shipdate.
        shipdate_hi (str): exclusive upper bound on l_shipdate.

    Returns:
        cudf.DataFrame: columns [s_name, s_address], sorted by s_name.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    if len(nation_filtered) == 0:
        return _empty_supplier_result(df_supplier)

    supplier_in_nation = df_supplier.merge(
        nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)
    if len(supplier_in_nation) == 0:
        return _empty_supplier_result(df_supplier)

    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]
    if len(filtered_part) == 0:
        return _empty_supplier_result(df_supplier)

    filtered_partsupp = df_partsupp.merge(
        filtered_part,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]].reset_index(drop=True)

    if len(filtered_partsupp) == 0:
        return _empty_supplier_result(df_supplier)

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_shipdate_days_series = (
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    l_partkey_t = torch.as_tensor(df_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(l_shipdate_days_series.to_cupy(), dtype=torch.int32)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.int64)

    qmask_t = _query_core(
        l_partkey_t,
        l_suppkey_t,
        l_quantity_t,
        l_shipdate_days_t,
        ps_partkey_t,
        ps_suppkey_t,
        ps_availqty_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    qmask = cudf.Series(qmask_t).astype("bool")
    qualifying_suppkeys = (
        filtered_partsupp[qmask][["ps_suppkey"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if len(qualifying_suppkeys) == 0:
        return _empty_supplier_result(df_supplier)

    result = supplier_in_nation.merge(
        qualifying_suppkeys,
        left_on="s_suppkey",
        right_on="ps_suppkey",
        how="inner",
    )[["s_name", "s_address"]]

    result = result.sort_values("s_name").reset_index(drop=True)
    return result
