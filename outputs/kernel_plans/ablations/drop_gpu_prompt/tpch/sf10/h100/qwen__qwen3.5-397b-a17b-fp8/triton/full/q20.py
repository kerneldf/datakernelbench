import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton
import triton.language as tl

_KERNEL_SOURCE = r"""
import triton
import triton.language as tl

@triton.jit
def _ps_li_join_kernel(
    ps_keys_ptr, ps_avail_ptr, ps_supp_ptr,
    li_keys_ptr, li_sums_ptr,
    out_supp_ptr, out_mask_ptr,
    n_ps, n_li,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps
    
    ps_keys = tl.load(ps_keys_ptr + offs, mask=mask, other=0)
    ps_avail = tl.load(ps_avail_ptr + offs, mask=mask, other=0.0)
    ps_supp = tl.load(ps_supp_ptr + offs, mask=mask, other=0)
    
    # Binary search for each lane
    low = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    high = tl.full([BLOCK_SIZE], n_li, dtype=tl.int32)
    
    for _ in tl.static_range(32):
        mid = (low + high) // 2
        valid_mid = mid < n_li
        key_mid = tl.load(li_keys_ptr + mid, mask=valid_mid, other=0)
        
        less = (key_mid < ps_keys) & valid_mid
        low = tl.where(less, mid + 1, low)
        high = tl.where(less, high, mid)
        
    idx = low
    valid_idx = idx < n_li
    found_key = tl.load(li_keys_ptr + idx, mask=valid_idx, other=-1)
    is_match = (found_key == ps_keys) & valid_idx
    
    li_sum = tl.load(li_sums_ptr + idx, mask=is_match, other=0.0)
    qualify = is_match & (ps_avail > 0.5 * li_sum)
    
    tl.store(out_supp_ptr + offs, ps_supp, mask=mask & qualify)
    tl.store(out_mask_ptr + offs, qualify.to(tl.int1), mask=mask)

@triton.jit
def _supp_filter_kernel(
    supp_keys_ptr, supp_idx_ptr,
    qual_keys_ptr,
    out_idx_ptr, out_mask_ptr,
    n_supp, n_qual,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_supp
    
    supp_keys = tl.load(supp_keys_ptr + offs, mask=mask, other=0)
    supp_idx = tl.load(supp_idx_ptr + offs, mask=mask, other=0)
    
    low = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    high = tl.full([BLOCK_SIZE], n_qual, dtype=tl.int32)
    
    for _ in tl.static_range(32):
        mid = (low + high) // 2
        valid_mid = mid < n_qual
        key_mid = tl.load(qual_keys_ptr + mid, mask=valid_mid, other=0)
        
        less = (key_mid < supp_keys) & valid_mid
        low = tl.where(less, mid + 1, low)
        high = tl.where(less, high, mid)
        
    idx = low
    valid_idx = idx < n_qual
    found_key = tl.load(qual_keys_ptr + idx, mask=valid_idx, other=-1)
    is_match = (found_key == supp_keys) & valid_idx
    
    tl.store(out_idx_ptr + offs, supp_idx, mask=mask & is_match)
    tl.store(out_mask_ptr + offs, is_match.to(tl.int1), mask=mask)
"""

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

def _query_core(
    ps_keys: torch.Tensor,
    ps_avail: torch.Tensor,
    ps_supp: torch.Tensor,
    li_keys: torch.Tensor,
    li_sums: torch.Tensor,
    supp_keys: torch.Tensor,
    supp_idx: torch.Tensor,
) -> torch.Tensor:
    """
    Triton-based join and filter.
    1. Join partsupp with aggregated lineitem (binary search).
    2. Filter supplier by qualifying partsupp suppkeys (binary search).
    """
    device = ps_keys.device
    n_ps = ps_keys.numel()
    n_li = li_keys.numel()
    n_supp = supp_keys.numel()
    
    # Kernel 1: PS-LI Join
    block_size = 1024
    grid_ps = (triton.cdiv(n_ps, block_size),)
    out_supp = torch.zeros(n_ps, dtype=torch.int64, device=device)
    out_mask_ps = torch.empty(n_ps, dtype=torch.int1, device=device)
    
    _K._ps_li_join_kernel[grid_ps](
        ps_keys, ps_avail, ps_supp,
        li_keys, li_sums,
        out_supp, out_mask_ps,
        n_ps, n_li,
        BLOCK_SIZE=block_size,
    )
    
    # Extract qualifying suppkeys and unique them
    qual_supp = out_supp[out_mask_ps.to(torch.bool)]
    if qual_supp.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    
    qual_supp_unique = torch.unique(qual_supp)
    n_qual = qual_supp_unique.numel()
    
    # Kernel 2: Supplier Filter
    grid_supp = (triton.cdiv(n_supp, block_size),)
    out_idx = torch.zeros(n_supp, dtype=torch.int64, device=device)
    out_mask_supp = torch.empty(n_supp, dtype=torch.int1, device=device)
    
    _K._supp_filter_kernel[grid_supp](
        supp_keys, supp_idx,
        qual_supp_unique,
        out_idx, out_mask_supp,
        n_supp, n_qual,
        BLOCK_SIZE=block_size,
    )
    
    return out_idx[out_mask_supp.to(torch.bool)]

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
    Description: TPC-H Q20 optimized with Triton. 
                 Uses cuDF for initial filtering and string ops.
                 Uses Torch sort/unique for grouping prep.
                 Uses Triton kernels for fused join/filter (binary search) to avoid large hash maps.
    Params:
        name_prefix (str): prefix filter for p_name.
        nation_name (str): nation filter for supplier.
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

    # Filter part
    part_mask = df_part["p_name"].str.startswith(name_prefix)
    filtered_part = df_part[part_mask][["p_partkey"]]

    # Filter partsupp
    filtered_partsupp = df_partsupp.merge(
        filtered_part, left_on="ps_partkey", right_on="p_partkey", how="inner"
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]

    # Filter lineitem
    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    li_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    filtered_lineitem = df_lineitem[li_mask][["l_partkey", "l_suppkey", "l_quantity"]]

    # Filter supplier
    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)
    
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Tensors
    li_partkey = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    li_suppkey = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    li_quantity = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.float64)

    s_suppkey = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    # Aggregate Lineitem: Sort + Unique + Scatter
    li_keys = (li_partkey << 32) | li_suppkey
    li_keys_sorted, li_sort_idx = torch.sort(li_keys)
    li_qty_sorted = li_quantity[li_sort_idx]
    
    li_uniq_keys, li_group_ids = torch.unique_consecutive(li_keys_sorted, return_inverse=True)
    li_sums = torch.zeros(li_uniq_keys.numel(), dtype=torch.float64, device=li_keys.device)
    li_sums.scatter_add_(0, li_group_ids, li_qty_sorted)

    # Prepare Partsupp: Sort by key
    ps_keys = (ps_partkey << 32) | ps_suppkey
    ps_keys_sorted, ps_sort_idx = torch.sort(ps_keys)
    ps_avail_sorted = ps_availqty[ps_sort_idx]
    ps_supp_sorted = ps_suppkey[ps_sort_idx]

    # Core Triton Logic
    selected_idx_t = _query_core(
        ps_keys_sorted, ps_avail_sorted, ps_supp_sorted,
        li_uniq_keys, li_sums,
        s_suppkey, s_row_idx,
    )

    # Materialize
    if selected_idx_t.numel() == 0:
        return supplier_in_nation.iloc[0:0][["s_name", "s_address"]]
        
    selected_idx_cudf = cudf.Series(selected_idx_t)
    result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
