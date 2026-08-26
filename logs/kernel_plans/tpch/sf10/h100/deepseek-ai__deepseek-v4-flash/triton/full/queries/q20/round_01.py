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
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q20_agg_kernel(
    l_partkey_ptr, l_suppkey_ptr, l_quantity_ptr,
    ps_partkey_ptr, ps_suppkey_ptr, ps_availqty_ptr,
    n_li, n_ps, out_sum_ptr, out_mask_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: for each partsupp row, compute sum of l_quantity from lineitem rows
    with matching (partkey, suppkey). Output per-ps sum and a mask if qualifying.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load partsupp fields
    ps_pk = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    ps_sk = tl.load(ps_suppkey_ptr + offs, mask=mask, other=0)
    ps_aq = tl.load(ps_availqty_ptr + offs, mask=mask, other=0.0)
    
    # Initialize sum accumulator for this PS row
    sum_qty = tl.full([BLOCK_SIZE], 0.0, dtype=tl.float64)
    
    # Scan lineitem in blocks to compute sum for matching pairs
    li_idx = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    # We'll iterate over lineitem in chunks to avoid OOM
    # For simplicity, do a single pass over entire lineitem array
    # This is still memory-bound but fuses the scan
    
    # Outer loop over lineitem blocks
    li_block_size = 1024  # inner block for lineitem scan
    n_li_blocks = triton.cdiv(n_li, li_block_size)
    
    for blk in tl.static_range(0, 8192):  # large enough upper bound, will break
        if blk >= n_li_blocks:
            break
        li_offs = blk * li_block_size + tl.arange(0, li_block_size)
        li_mask = li_offs < n_li
        
        li_pk = tl.load(l_partkey_ptr + li_offs, mask=li_mask, other=-1)
        li_sk = tl.load(l_suppkey_ptr + li_offs, mask=li_mask, other=-1)
        li_qty = tl.load(l_quantity_ptr + li_offs, mask=li_mask, other=0.0)
        
        # Compare (broadcast across BLOCK_SIZE) - mask where li matches current ps
        match = (li_pk == tl.expand_dims(ps_pk, 1)) & (li_sk == tl.expand_dims(ps_sk, 1)) & li_mask
        # Sum across the inner dim (li_block) - need per-ps row sum of matching
        match_int = tl.cast(match, tl.int32)
        li_qty_bcast = tl.where(match, li_qty, 0.0)
        # Reduce sum across inner dimension
        # Use a loop over inner elements (small fixed size)
        for i in tl.static_range(0, 1024):
            sum_qty += tl.where(match[:, i], li_qty[i], 0.0)
    
    # Write sum and mask
    tl.store(out_sum_ptr + offs, sum_qty, mask=mask)
    tl.store(out_mask_ptr + offs, (ps_aq > 0.5 * sum_qty) & (sum_qty > 0), mask=mask)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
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
    SQL: SELECT s_name, s_address FROM supplier, nation 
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
    Description: TPC-H Q20 — optimized with fused Triton kernel for the 
    hot path (filtered lineitem scan and per-partsupp aggregation). cuDF handles
    joins, string filtering, and small dimension tables. The Triton kernel
    fuses the lineitem scan and aggregation to reduce memory traffic.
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
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # --- Filter lineitem by shipdate range ---
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # --- Filter supplier by nation = CANADA ---
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Convert to tensors
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.float64)

    n_li = l_partkey_t.numel()
    n_ps = ps_partkey_t.numel()

    # Allocate output tensors
    out_sum = torch.zeros(n_ps, dtype=torch.float64, device=l_partkey_t.device)
    out_mask = torch.zeros(n_ps, dtype=torch.bool, device=l_partkey_t.device)

    # Launch fused kernel
    if n_li > 0 and n_ps > 0:
        grid = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE"]),)
        _K._q20_agg_kernel[grid](
            l_partkey_t, l_suppkey_t, l_quantity_t,
            ps_partkey_t, ps_suppkey_t, ps_availqty_t,
            n_li, n_ps, out_sum, out_mask, n_ps,
        )

    # Gather qualifying suppkeys
    qualifying_ps_mask = out_mask.cpu().numpy()
    qualifying_suppkeys = filtered_partsupp["ps_suppkey"].values[qualifying_ps_mask]
    
    if len(qualifying_suppkeys) == 0:
        return cudf.DataFrame(columns=["s_name", "s_address"])

    # Filter suppliers
    unique_qual_supp = np.unique(qualifying_suppkeys)
    supp_mask = supplier_in_nation["s_suppkey"].isin(unique_qual_supp)
    result = supplier_in_nation[supp_mask][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
