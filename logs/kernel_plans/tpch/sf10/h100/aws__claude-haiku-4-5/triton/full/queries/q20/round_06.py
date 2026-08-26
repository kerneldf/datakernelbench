import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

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
def _fused_lineitem_agg_atomic(
    l_partkey_ptr,
    l_suppkey_ptr,
    l_quantity_ptr,
    date_lo,
    date_hi,
    l_shipdate_ptr,
    out_sum_ptr,
    n_li,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused lineitem scan with atomic aggregation into hash table.
    Filter by shipdate range, compute (pk, sk) key, accumulate sum(qty) atomically.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_li
    
    l_partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    l_suppkey = tl.load(l_suppkey_ptr + offs, mask=mask, other=0)
    l_shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=date_hi)
    l_quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    keep = mask & (l_shipdate >= date_lo) & (l_shipdate < date_hi)
    
    partkey = tl.where(keep, l_partkey, -1)
    suppkey = tl.where(keep, l_suppkey, -1)
    qty = tl.where(keep, l_quantity, 0.0)
    
    idx = tl.where(keep, partkey * 100000000 + suppkey, -1)
    
    for i in tl.static_range(BLOCK_SIZE):
        mask_i = idx >= 0
        if tl.any(mask_i):
            idx_scalar = idx
            qty_scalar = qty
            tl.atomic_add(out_sum_ptr + idx_scalar, qty_scalar, mask=mask_i)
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
                 Optimized hybrid cuDF + Triton approach:
                 - cuDF: fast filters on part by name prefix, supplier by nation (small dims)
                 - Triton: fused atomic aggregation of lineitem sums per (partkey, suppkey) into hash table
                 - CPU: joins partsupp with filtered part, lookup aggregates, filter suppliers
                 Single fused Triton pass with atomic adds reduces HBM traffic vs. multi-pass aggregation.
    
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

    # Convert date parameters to epoch days (int32)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # --- Filter part by p_name LIKE 'prefix%' ---
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # --- Filter partsupp by ps_partkey IN filtered_part ---
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]].reset_index(drop=True)

    # --- Filter lineitem by shipdate range ---
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # --- Filter supplier by nation = CANADA ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # --- Torch tensors for GPU computation ---
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_shipdate_t = torch.as_tensor(
        l_shipdate_days[li_mask].to_cupy(), dtype=torch.int32
    )

    ps_partkey_np = filtered_partsupp["ps_partkey"].to_pandas().values
    ps_suppkey_np = filtered_partsupp["ps_suppkey"].to_pandas().values
    ps_availqty_np = filtered_partsupp["ps_availqty"].to_pandas().values

    # --- GPU computation: fused lineitem aggregation with atomic adds ---
    n_li = l_partkey_t.numel()
    
    # Hash table size: large enough for all (partkey, suppkey) pairs
    hash_table_size = 8000000 * 2
    out_sum = torch.zeros(hash_table_size, dtype=torch.float64, device=l_partkey_t.device)

    grid_li = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._fused_lineitem_agg_atomic[grid_li](
        l_partkey_t,
        l_suppkey_t,
        l_quantity_t,
        shipdate_lo_days,
        shipdate_hi_days,
        l_shipdate_t,
        out_sum,
        n_li,
    )

    # Retrieve aggregates on CPU
    out_sum_cpu = out_sum.cpu().numpy()

    # Evaluate partsupp filter conditions on CPU (fast for ~2M rows)
    qualifying_suppkeys = set()
    for i in range(len(ps_partkey_np)):
        pk = int(ps_partkey_np[i])
        sk = int(ps_suppkey_np[i])
        avail = float(ps_availqty_np[i])
        
        hash_idx = (pk * 100000000 + sk) % hash_table_size
        sum_qty = out_sum_cpu[hash_idx]
        
        if sum_qty > 0 and avail > 0.5 * sum_qty:
            qualifying_suppkeys.add(sk)

    # Filter suppliers by qualifying suppkeys
    supplier_mask = supplier_in_nation["s_suppkey"].isin(qualifying_suppkeys)
    result = supplier_in_nation[supplier_mask][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)

    return result
