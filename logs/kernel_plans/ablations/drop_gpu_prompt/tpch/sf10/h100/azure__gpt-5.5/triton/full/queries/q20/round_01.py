import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _pair_key(part, supp):
    return part * 2147483648 + supp


@triton.jit
def _slot_hash(key, table_mask):
    x = key ^ (key >> 32)
    x = x * 1103515245 + 12345
    x = x ^ (x >> 16)
    return x & table_mask


@triton.jit
def _build_pair_hash_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    pair_key_table_ptr,
    pair_index_table_ptr,
    table_mask,
    MAX_PROBE: tl.constexpr,
):
    idx = tl.program_id(0)
    p = tl.load(ps_partkey_ptr + idx)
    s = tl.load(ps_suppkey_ptr + idx)
    key = _pair_key(p, s)
    h = _slot_hash(key, table_mask)
    done = False

    for step in tl.static_range(0, MAX_PROBE):
        cur_key = tl.where(done, -1, key)
        slot = (h + step) & table_mask
        old = tl.atomic_cas(pair_key_table_ptr + slot, -1, cur_key, sem="relaxed")
        ok = (old == -1) | (old == cur_key)
        write = (~done) & ok
        tl.store(pair_index_table_ptr + slot, idx, mask=write)
        done = done | ok


@triton.jit
def _scan_lineitem_sum_kernel(
    l_partkey_ptr,
    l_suppkey_ptr,
    l_quantity_ptr,
    l_shipdate_days_ptr,
    pair_key_table_ptr,
    pair_index_table_ptr,
    ps_sum_qty_ptr,
    n_lineitem,
    date_lo,
    date_hi,
    table_mask,
    MAX_PROBE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_lineitem

    shipdate = tl.load(l_shipdate_days_ptr + offs, mask=in_bounds, other=date_hi)
    in_date = in_bounds & (shipdate >= date_lo) & (shipdate < date_hi)

    part = tl.load(l_partkey_ptr + offs, mask=in_date, other=0)
    supp = tl.load(l_suppkey_ptr + offs, mask=in_date, other=0)
    key = _pair_key(part, supp)
    h = _slot_hash(key, table_mask)

    active = in_date
    found = tl.full((BLOCK_SIZE,), False, tl.int1)
    ps_idx = tl.full((BLOCK_SIZE,), 0, tl.int64)

    for step in tl.static_range(0, MAX_PROBE):
        probe = active & (~found)
        slot = (h + step) & table_mask
        stored_key = tl.load(pair_key_table_ptr + slot, mask=probe, other=-2)
        hit = probe & (stored_key == key)
        empty = probe & (stored_key == -1)
        hit_idx = tl.load(pair_index_table_ptr + slot, mask=hit, other=0)
        ps_idx = tl.where(hit, hit_idx, ps_idx)
        found = found | hit
        active = active & (~empty)

    qty = tl.load(l_quantity_ptr + offs, mask=found, other=0.0)
    tl.atomic_add(ps_sum_qty_ptr + ps_idx, qty, sem="relaxed", mask=found)


@triton.jit
def _qualifying_supplier_set_kernel(
    ps_suppkey_ptr,
    ps_availqty_ptr,
    ps_sum_qty_ptr,
    supp_set_ptr,
    table_mask,
    MAX_PROBE: tl.constexpr,
):
    idx = tl.program_id(0)
    supp = tl.load(ps_suppkey_ptr + idx)
    avail_i = tl.load(ps_availqty_ptr + idx)
    sum_qty = tl.load(ps_sum_qty_ptr + idx)

    avail = avail_i.to(tl.float64)
    qual = (sum_qty > 0.0) & (avail > (sum_qty * 0.5))
    h = _slot_hash(supp, table_mask)
    done = ~qual

    for step in tl.static_range(0, MAX_PROBE):
        cur_key = tl.where(done, -1, supp)
        slot = (h + step) & table_mask
        old = tl.atomic_cas(supp_set_ptr + slot, -1, cur_key, sem="relaxed")
        ok = (old == -1) | (old == cur_key)
        done = done | ok


@triton.jit
def _select_supplier_rows_kernel(
    s_suppkey_ptr,
    supp_set_ptr,
    out_idx_ptr,
    out_count_ptr,
    n_supplier,
    table_mask,
    MAX_PROBE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_supplier

    supp = tl.load(s_suppkey_ptr + offs, mask=mask, other=-3)
    h = _slot_hash(supp, table_mask)

    active = mask
    found = tl.full((BLOCK_SIZE,), False, tl.int1)

    for step in tl.static_range(0, MAX_PROBE):
        probe = active & (~found)
        slot = (h + step) & table_mask
        stored = tl.load(supp_set_ptr + slot, mask=probe, other=-2)
        hit = probe & (stored == supp)
        empty = probe & (stored == -1)
        found = found | hit
        active = active & (~empty)

    pos = tl.atomic_add(out_count_ptr, 1, sem="relaxed", mask=found)
    tl.store(out_idx_ptr + pos, offs, mask=found)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load generated Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _next_power_of_2(x: int) -> int:
    """Return a power-of-two table size used by GPU open-addressing hash tables."""
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _empty_supplier_result(supplier_in_nation: cudf.DataFrame) -> cudf.DataFrame:
    """Create an empty cuDF result with the exact SELECT column order."""
    return supplier_in_nation[["s_name", "s_address"]].head(0).reset_index(drop=True)


def _to_torch_i64(series: cudf.Series) -> torch.Tensor:
    """Expose a cuDF integer column as a GPU torch int64 tensor without CPU materialization."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int64)


def _launch_q20_triton(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    max_probe: int = 64,
    scan_block_size: int = 256,
    select_block_size: int = 256,
) -> torch.Tensor:
    """
    Run the Q20 hot path on GPU with Triton.

    Work performed here:
      * Triton builds a small open-addressed hash table for filtered partsupp pairs.
      * Triton scans lineitem once, fusing date filtering, pair lookup, and fp64 sum aggregation.
      * Triton builds a qualifying supplier set and probes CANADA suppliers.

    This avoids the reference torch.unique/scatter over concatenated pairs and avoids materializing
    a filtered lineitem table for the aggregate, making the dominant lineitem pass bandwidth-oriented.
    """
    n_ps = int(ps_partkey.numel())
    n_lineitem = int(l_partkey.numel())
    n_supplier = int(s_suppkey.numel())
    device = l_partkey.device

    if n_ps == 0 or n_lineitem == 0 or n_supplier == 0:
        return torch.empty(0, dtype=torch.int64, device=device)

    pair_table_size = _next_power_of_2(max(16, n_ps * 8))
    pair_key_table = torch.full((pair_table_size,), -1, dtype=torch.int64, device=device)
    pair_index_table = torch.full((pair_table_size,), -1, dtype=torch.int64, device=device)
    ps_sum_qty = torch.zeros((n_ps,), dtype=torch.float64, device=device)

    _K._build_pair_hash_kernel[(n_ps,)](
        ps_partkey,
        ps_suppkey,
        pair_key_table,
        pair_index_table,
        pair_table_size - 1,
        MAX_PROBE=max_probe,
    )

    grid_scan = (triton.cdiv(n_lineitem, scan_block_size),)
    _K._scan_lineitem_sum_kernel[grid_scan](
        l_partkey,
        l_suppkey,
        l_quantity,
        l_shipdate_days,
        pair_key_table,
        pair_index_table,
        ps_sum_qty,
        n_lineitem,
        shipdate_lo_days,
        shipdate_hi_days,
        pair_table_size - 1,
        MAX_PROBE=max_probe,
        BLOCK_SIZE=scan_block_size,
    )

    supp_table_size = _next_power_of_2(max(16, n_ps * 4))
    supp_set = torch.full((supp_table_size,), -1, dtype=torch.int64, device=device)

    _K._qualifying_supplier_set_kernel[(n_ps,)](
        ps_suppkey,
        ps_availqty,
        ps_sum_qty,
        supp_set,
        supp_table_size - 1,
        MAX_PROBE=max_probe,
    )

    out_idx = torch.empty((n_supplier,), dtype=torch.int64, device=device)
    out_count = torch.zeros((1,), dtype=torch.int64, device=device)

    grid_select = (triton.cdiv(n_supplier, select_block_size),)
    _K._select_supplier_rows_kernel[grid_select](
        s_suppkey,
        supp_set,
        out_idx,
        out_count,
        n_supplier,
        supp_table_size - 1,
        MAX_PROBE=max_probe,
        BLOCK_SIZE=select_block_size,
    )

    selected_count = int(out_count.item())
    if selected_count == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    return out_idx[:selected_count]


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
        TPC-H Q20. cuDF performs string filtering, the small part/partsupp join, and the small
        nation/supplier join. The bulk lineitem aggregate and supplier membership test run in
        fused Triton GPU kernels: a partsupp-pair hash table is built, lineitem is scanned once
        with date filtering and conditional key loads, quantities are atomically accumulated in
        fp64, and qualifying supplier keys are probed. This replaces the reference torch.unique
        grouped aggregation with a lower-temporary, bandwidth-focused GPU path.

    Params:
        tables: mapping of TPC-H table names to cuDF DataFrames.
        name_prefix: prefix for p_name, equivalent to LIKE '<prefix>%'.
        nation_name: nation filter for supplier rows.
        shipdate_lo: inclusive lower shipdate bound.
        shipdate_hi: exclusive upper shipdate bound.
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

    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    if len(supplier_in_nation) == 0 or len(filtered_part) == 0:
        return _empty_supplier_result(supplier_in_nation)

    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    if len(filtered_partsupp) == 0:
        return _empty_supplier_result(supplier_in_nation)

    l_shipdate_days_series = (
        (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    )

    l_partkey_t = _to_torch_i64(df_lineitem["l_partkey"])
    l_suppkey_t = _to_torch_i64(df_lineitem["l_suppkey"])
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(l_shipdate_days_series.to_cupy(), dtype=torch.int32)

    ps_partkey_t = _to_torch_i64(filtered_partsupp["ps_partkey"])
    ps_suppkey_t = _to_torch_i64(filtered_partsupp["ps_suppkey"])
    ps_availqty_t = _to_torch_i64(filtered_partsupp["ps_availqty"])

    s_suppkey_t = _to_torch_i64(supplier_in_nation["s_suppkey"])

    selected_idx_t = _launch_q20_triton(
        l_partkey_t,
        l_suppkey_t,
        l_quantity_t,
        l_shipdate_days_t,
        ps_partkey_t,
        ps_suppkey_t,
        ps_availqty_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    if int(selected_idx_t.numel()) == 0:
        return _empty_supplier_result(supplier_in_nation)

    selected_idx_cudf = cudf.Series(selected_idx_t)
    selected = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()]
    result = selected[["s_name", "s_address"]].sort_values("s_name").reset_index(drop=True)
    return result
