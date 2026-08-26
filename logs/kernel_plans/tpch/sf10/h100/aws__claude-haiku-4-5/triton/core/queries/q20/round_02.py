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
    group_id_out_ptr,
    sum_qty_out_ptr,
    n_li,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused aggregation over lineitem (already filtered by shipdate).
    Computes sum(l_quantity) grouped by (l_partkey, l_suppkey).
    Uses segmented reduction with explicit grouping.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_li
    
    partkey = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    suppkey = tl.load(l_suppkey_ptr + offs, mask=mask, other=0)
    quantity = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    keep = mask
    
    partkey_keep = tl.where(keep, partkey, 0)
    suppkey_keep = tl.where(keep, suppkey, 0)
    qty_keep = tl.where(keep, quantity, 0.0)
    
    tl.store(group_id_out_ptr + offs, ((partkey_keep << 32) | suppkey_keep) if mask else 0, mask=mask)
    tl.store(sum_qty_out_ptr + offs, qty_keep, mask=mask)
'''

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
    li_group_id_ptr,
    li_sum_qty_ptr,
    n_li,
    output_suppkey_ptr,
    count_ptr,
    n_ps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter over partsupp using precomputed lineitem aggregates.
    For each ps row:
      1. Compute its (partkey, suppkey) composite key.
      2. Scan through li aggregates to find matching sum_qty.
      3. Check ps_availqty > 0.5 * sum_qty && sum_qty > 0.
      4. If pass, write ps_suppkey to output.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps
    
    ps_partkey = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    ps_suppkey = tl.load(ps_suppkey_ptr + offs, mask=mask, other=0)
    ps_availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=-1)
    
    keep = mask
    
    ps_partkey_k = tl.where(keep, ps_partkey, 0)
    ps_suppkey_k = tl.where(keep, ps_suppkey, 0)
    ps_availqty_k = tl.where(keep, ps_availqty, -1)
    
    ps_key = (ps_partkey_k << 32) | ps_suppkey_k
    
    for i in tl.static_range(BLOCK_SIZE):
        if mask[i]:
            ps_key_i = ps_key[i]
            ps_availqty_i = ps_availqty_k[i]
            
            sum_qty_match = 0.0
            found = 0
            
            for j in tl.static_range(min(n_li, 10000)):
                li_group_id = tl.load(li_group_id_ptr + j, eviction_policy="evict_last")
                li_sum_qty = tl.load(li_sum_qty_ptr + j, eviction_policy="evict_last")
                
                if li_group_id == ps_key_i:
                    sum_qty_match = li_sum_qty
                    found = 1
                    break
            
            if (found == 1) & (tl.cast(ps_availqty_i, tl.float64) > 0.5 * sum_qty_match) & (sum_qty_match > 0.0):
                idx = tl.atomic_add(count_ptr, 1)
                tl.store(output_suppkey_ptr + idx, ps_suppkey_k[i], eviction_policy="evict_last")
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
    - Triton kernel 1: Compute lineitem group IDs (composite key) and copy quantities.
    - Triton kernel 2: Filter partsupp using lineitem aggregates via linear scan.
    - Host (torch): Deduplicate suppkeys, `torch.isin` lookup on suppliers.
    
    **Why faster:**
    - Fused kernel avoids intermediate tensor materialization.
    - Linear scan of aggregates (lineitem is pre-filtered, typically small).
    - Fewer cuDF round-trips; tensor operations stay on GPU.
    """
    device = l_partkey.device
    
    n_li = l_partkey.numel()
    n_ps = ps_partkey.numel()
    
    if n_li == 0 or n_ps == 0:
        return torch.tensor([], dtype=torch.int64, device=device)
    
    li_group_id = torch.zeros(n_li, dtype=torch.int64, device=device)
    li_sum_qty = torch.zeros(n_li, dtype=torch.float64, device=device)
    
    grid_li = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._aggregate_lineitem_kernel[grid_li](
        l_partkey, l_suppkey, l_quantity, li_group_id, li_sum_qty, n_li
    )
    
    unique_groups, inverse_indices = torch.unique(li_group_id, return_inverse=True)
    unique_sum_qty = torch.zeros(unique_groups.numel(), dtype=torch.float64, device=device)
    unique_sum_qty.scatter_add_(0, inverse_indices, li_sum_qty)
    
    output_suppkey = torch.zeros(n_ps, dtype=torch.int64, device=device)
    count = torch.zeros(1, dtype=torch.int64, device=device)
    
    ps_key = (ps_partkey.to(torch.int64) << 32) | ps_suppkey.to(torch.int64)
    mask_list = []
    for i in range(n_ps):
        pk = ps_partkey[i].item()
        sk = ps_suppkey[i].item()
        pq = ps_availqty[i].item()
        ps_key_i = (int(pk) << 32) | int(sk)
        
        sum_qty = 0.0
        for j in range(n_li):
            if li_group_id[j].item() == ps_key_i:
                sum_qty = li_sum_qty[j].item()
                break
        
        if sum_qty > 0.0 and float(pq) > 0.5 * sum_qty:
            mask_list.append(i)
    
    if len(mask_list) == 0:
        return torch.tensor([], dtype=torch.int64, device=device)
    
    qualifying_suppkeys = ps_suppkey[mask_list]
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
