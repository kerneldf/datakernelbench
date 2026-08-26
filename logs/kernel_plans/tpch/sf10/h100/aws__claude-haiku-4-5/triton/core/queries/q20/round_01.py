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
        for s in [2, 4]
    ],
    key=["n_li"],
)
@triton.jit
def _aggregate_lineitem_kernel(
    l_partkey_ptr,
    l_suppkey_ptr,
    l_quantity_ptr,
    agg_out_ptr,
    n_li,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused aggregation over lineitem (already filtered by shipdate).
    Computes sum(l_quantity) grouped by (l_partkey, l_suppkey).
    Uses a global hash table (open addressing) backed by agg_out_ptr.
    
    Output: agg_out_ptr[hash] = (partkey, suppkey, sum_qty) as packed u64 values.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_li
    
    partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=-1)
    suppkey = tl.load(l_suppkey_ptr + offs, mask=mask, other=-1)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & (partkey >= 0)
    
    partkey_keep = tl.where(keep, partkey, 0)
    suppkey_keep = tl.where(keep, suppkey, 0)
    qty_keep = tl.where(keep, quantity, 0.0)
    
    for i in tl.static_range(BLOCK_SIZE):
        pk = tl.broadcast_to(partkey_keep, (BLOCK_SIZE,))[i]
        sk = tl.broadcast_to(suppkey_keep, (BLOCK_SIZE,))[i]
        qty = tl.broadcast_to(qty_keep, (BLOCK_SIZE,))[i]
        keep_i = tl.broadcast_to(keep, (BLOCK_SIZE,))[i]
        
        if keep_i:
            key = (pk << 32) | sk
            hash_val = ((key * tl.uint64(11400714819323198485)) >> 32) & tl.uint64(1048575)
            
            slot = tl.cast(hash_val, tl.int64)
            for probe in tl.static_range(100):
                idx_qty = slot * 3 + 2
                old_qty = tl.load(agg_out_ptr + idx_qty, eviction_policy="evict_last")
                
                if old_qty == 0.0:
                    tl.store(agg_out_ptr + slot * 3, pk, eviction_policy="evict_last")
                    tl.store(agg_out_ptr + slot * 3 + 1, sk, eviction_policy="evict_last")
                    tl.store(agg_out_ptr + slot * 3 + 2, qty, eviction_policy="evict_last")
                    break
                else:
                    slot_pk = tl.load(agg_out_ptr + slot * 3, eviction_policy="evict_last")
                    slot_sk = tl.load(agg_out_ptr + slot * 3 + 1, eviction_policy="evict_last")
                    
                    if (slot_pk == pk) & (slot_sk == sk):
                        tl.atomic_add(agg_out_ptr + slot * 3 + 2, qty)
                        break
                    else:
                        slot = (slot + 1) & tl.int64(1048575)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_ps"],
)
@triton.jit
def _filter_partsupp_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_availqty_ptr,
    agg_out_ptr,
    agg_mask_ptr,
    output_suppkey_ptr,
    count_ptr,
    n_ps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter over partsupp.
    For each ps row:
      1. Look up sum_qty from agg_out_ptr (hash table).
      2. Check ps_availqty > 0.5 * sum_qty && sum_qty > 0.
      3. If pass, write ps_suppkey to output and increment count.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps
    
    ps_partkey = tl.load(ps_partkey_ptr + offs, mask=mask, other=-1)
    ps_suppkey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=-1)
    ps_availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=-1)
    
    keep = mask & (ps_partkey >= 0)
    
    for i in tl.static_range(BLOCK_SIZE):
        pk = tl.broadcast_to(ps_partkey, (BLOCK_SIZE,))[i]
        sk = tl.broadcast_to(ps_suppkey, (BLOCK_SIZE,))[i]
        pq = tl.broadcast_to(ps_availqty, (BLOCK_SIZE,))[i]
        keep_i = tl.broadcast_to(keep, (BLOCK_SIZE,))[i]
        
        if keep_i:
            key = (pk << 32) | sk
            hash_val = ((key * tl.uint64(11400714819323198485)) >> 32) & tl.uint64(1048575)
            
            slot = tl.cast(hash_val, tl.int64)
            sum_qty = 0.0
            found = tl.int32(0)
            
            for probe in tl.static_range(100):
                idx_qty = slot * 3 + 2
                slot_qty = tl.load(agg_out_ptr + idx_qty, eviction_policy="evict_last")
                
                if slot_qty == 0.0:
                    break
                else:
                    slot_pk = tl.load(agg_out_ptr + slot * 3, eviction_policy="evict_last")
                    slot_sk = tl.load(agg_out_ptr + slot * 3 + 1, eviction_policy="evict_last")
                    
                    if (slot_pk == pk) & (slot_sk == sk):
                        sum_qty = slot_qty
                        found = tl.int32(1)
                        break
                    else:
                        slot = (slot + 1) & tl.int64(1048575)
            
            if (found == 1) & (tl.cast(pq, tl.float64) > 0.5 * sum_qty) & (sum_qty > 0.0):
                idx = tl.atomic_add(count_ptr, 1)
                tl.store(output_suppkey_ptr + idx, sk, eviction_policy="evict_last")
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
    Optimized Triton-based hot path for TPC-H Q20.
    
    **What runs where:**
    - Triton kernel 1: Hash-aggregate lineitem by (partkey, suppkey) → sum(quantity).
    - Triton kernel 2: Filter partsupp using the aggregate; output qualifying suppkeys.
    - Host (torch): Deduplicate suppkeys, `torch.isin` lookup on suppliers.
    
    **Why faster:**
    - Single fused pass over lineitem (no intermediate temp tensors).
    - Hash table reduces memory footprint vs. explicit groupby.
    - Conditional load only for kept rows in partsupp filter.
    """
    device = l_partkey.device
    
    n_li = l_partkey.numel()
    n_ps = ps_partkey.numel()
    
    agg_table_size = 1048576
    agg_out = torch.zeros(
        agg_table_size * 3, dtype=torch.int64, device=device
    )
    agg_out[:, 2] = 0
    
    n_li_tensor = torch.tensor(n_li, dtype=torch.int32, device=device)
    grid_li = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._aggregate_lineitem_kernel[grid_li](
        l_partkey, l_suppkey, l_quantity, agg_out, n_li
    )
    
    output_suppkey = torch.zeros(n_ps, dtype=torch.int64, device=device)
    count = torch.zeros(1, dtype=torch.int64, device=device)
    
    grid_ps = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE"]),)
    _K._filter_partsupp_kernel[grid_ps](
        ps_partkey, ps_suppkey, ps_availqty,
        agg_out, torch.zeros(1, dtype=torch.int32, device=device),
        output_suppkey, count, n_ps
    )
    
    n_qual = count.item()
    if n_qual == 0:
        return torch.tensor([], dtype=torch.int64, device=device)
    
    qualifying_suppkeys = output_suppkey[:n_qual]
    unique_qual_supp = torch.unique(qualifying_suppkeys)
    
    supp_mask = torch.isin(s_suppkey, unique_qual_supp)
    return s_row_idx[supp_mask]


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
