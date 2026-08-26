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
def _agg_lineitem_kernel(
    l_partkey_ptr,
    l_suppkey_ptr,
    l_quantity_ptr,
    n_li,
    agg_keys_ptr,
    agg_sums_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_li
    
    partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    suppkey = tl.load(l_suppkey_ptr + offs, mask=mask, other=0)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    group_key = (partkey << 32) | suppkey
    
    partkey_keep = tl.where(mask, partkey, 0)
    suppkey_keep = tl.where(mask, suppkey, 0)
    qty_keep = tl.where(mask, quantity, 0.0)
    
    for i in tl.static_range(BLOCK_SIZE):
        pk = partkey_keep[i] if i < BLOCK_SIZE else 0
        sk = suppkey_keep[i] if i < BLOCK_SIZE else 0
        qty = qty_keep[i] if i < BLOCK_SIZE else 0.0
        m = mask[i] if i < BLOCK_SIZE else False
        
        if m:
            key_i = (pk << 32) | sk
            slot = tl.cast((key_i * tl.uint64(11400714819323198485)) >> 32, tl.int64) & tl.int64(1048575)
            
            for probe in tl.static_range(100):
                stored_key = tl.load(agg_keys_ptr + slot, eviction_policy="evict_last")
                
                if stored_key == 0:
                    tl.atomic_cas(agg_keys_ptr + slot, 0, tl.cast(key_i, tl.int64))
                    tl.atomic_add(agg_sums_ptr + slot, qty)
                    break
                elif stored_key == tl.cast(key_i, tl.int64):
                    tl.atomic_add(agg_sums_ptr + slot, qty)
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
def _filter_ps_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_availqty_ptr,
    n_ps,
    agg_keys_ptr,
    agg_sums_ptr,
    out_suppkey_ptr,
    out_count_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps
    
    ps_partkey = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    ps_suppkey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=0)
    ps_availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=-1)
    
    pk_keep = tl.where(mask, ps_partkey, 0)
    sk_keep = tl.where(mask, ps_suppkey, 0)
    pq_keep = tl.where(mask, ps_availqty, -1)
    
    for i in tl.static_range(BLOCK_SIZE):
        pk = pk_keep[i] if i < BLOCK_SIZE else 0
        sk = sk_keep[i] if i < BLOCK_SIZE else 0
        pq = pq_keep[i] if i < BLOCK_SIZE else -1
        m = mask[i] if i < BLOCK_SIZE else False
        
        if m:
            ps_key = (pk << 32) | sk
            slot = tl.cast((ps_key * tl.uint64(11400714819323198485)) >> 32, tl.int64) & tl.int64(1048575)
            
            sum_qty = 0.0
            found = 0
            for probe in tl.static_range(100):
                stored_key = tl.load(agg_keys_ptr + slot, eviction_policy="evict_last")
                if stored_key == 0:
                    break
                elif stored_key == tl.cast(ps_key, tl.int64):
                    sum_qty = tl.load(agg_sums_ptr + slot, eviction_policy="evict_last")
                    found = 1
                    break
                else:
                    slot = (slot + 1) & tl.int64(1048575)
            
            if (found == 1) & (tl.cast(pq, tl.float64) > 0.5 * sum_qty) & (sum_qty > 0.0):
                idx = tl.atomic_add(out_count_ptr, 1)
                tl.store(out_suppkey_ptr + idx, sk, eviction_policy="evict_last")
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
    
    Uses fused Triton kernels with hash tables to aggregate lineitem
    and filter partsupp, avoiding large intermediate tensors.
    """
    device = l_partkey.device
    
    n_li = l_partkey.numel()
    n_ps = ps_partkey.numel()
    
    if n_li == 0 or n_ps == 0:
        return torch.tensor([], dtype=torch.int64, device=device)
    
    agg_table_size = 1048576
    agg_keys = torch.zeros(agg_table_size, dtype=torch.int64, device=device)
    agg_sums = torch.zeros(agg_table_size, dtype=torch.float64, device=device)
    
    grid_li = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._agg_lineitem_kernel[grid_li](
        l_partkey, l_suppkey, l_quantity, n_li,
        agg_keys, agg_sums
    )
    
    out_suppkey = torch.zeros(n_ps, dtype=torch.int64, device=device)
    out_count = torch.zeros(1, dtype=torch.int64, device=device)
    
    grid_ps = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE"]),)
    _K._filter_ps_kernel[grid_ps](
        ps_partkey, ps_suppkey, ps_availqty, n_ps,
        agg_keys, agg_sums, out_suppkey, out_count
    )
    
    n_qual = int(out_count[0].item())
    if n_qual == 0:
        return torch.tensor([], dtype=torch.int64, device=device)
    
    qualifying_suppkeys = out_suppkey[:n_qual]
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
