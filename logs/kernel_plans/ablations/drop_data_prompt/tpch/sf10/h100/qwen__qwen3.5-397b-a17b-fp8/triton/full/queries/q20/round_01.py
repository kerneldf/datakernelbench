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
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q20_lineitem_agg_kernel(
    li_partkey_ptr,
    li_suppkey_ptr,
    li_quantity_ptr,
    li_shipdate_ptr,
    shipdate_lo,
    shipdate_hi,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: filter lineitem by shipdate range and accumulate quantities.
    Uses atomic add for aggregation - caller must provide pre-allocated zeroed output.
    Output is indexed by a simple hash of (partkey, suppkey) mod out_size.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load shipdate first for early filtering
    shipdate = tl.load(li_shipdate_ptr + offs, mask=mask, other=shipdate_hi)
    
    # Date filter
    keep = mask & (shipdate >= shipdate_lo) & (shipdate < shipdate_hi)
    
    # Load partkey and suppkey for qualifying rows
    partkey = tl.load(li_partkey_ptr + offs, mask=keep, other=0)
    suppkey = tl.load(li_suppkey_ptr + offs, mask=keep, other=0)
    quantity = tl.load(li_quantity_ptr + offs, mask=keep, other=0.0)
    
    # Create a hash index from (partkey, suppkey) - simple mixing
    # Use partkey as primary index, suppkey as secondary
    hash_val = (partkey * 31 + suppkey) & 0xFFFFFFFF
    hash_idx = hash_val % tl.constexpr(1048576)  # 1M bucket hash table
    
    # Atomic add quantity to hash bucket
    tl.atomic_add(out_ptr + hash_idx, quantity, sem="relaxed")


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_ps"],
    reset_to_zero=["qualifying_mask_ptr"],
)
@triton.jit
def _q20_partsupp_filter_kernel(
    ps_partkey_ptr,
    ps_suppkey_ptr,
    ps_availqty_ptr,
    li_partkey_ptr,
    li_suppkey_ptr,
    li_quantity_ptr,
    li_shipdate_ptr,
    li_n_elements,
    shipdate_lo,
    shipdate_hi,
    qualifying_mask_ptr,
    n_ps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    For each partsupp row, compute sum(l_quantity) for matching lineitem rows
    and check if ps_availqty > 0.5 * sum_qty.
    This is a nested loop approach - for each ps row, scan all li rows.
    Optimized: only scan li rows that pass date filter.
    """
    pid = tl.program_id(0)
    ps_offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    ps_mask = ps_offs < n_ps
    
    # Load partsupp data
    ps_partkey = tl.load(ps_partkey_ptr + ps_offs, mask=ps_mask, other=0)
    ps_suppkey = tl.load(ps_suppkey_ptr + ps_offs, mask=ps_mask, other=0)
    ps_availqty = tl.load(ps_availqty_ptr + ps_offs, mask=ps_mask, other=0.0)
    
    # For each ps row, accumulate matching li quantities
    # This is O(n_ps * n_li) but we can optimize with block-level parallelism
    # For now, use a simpler approach: each thread handles one ps row
    
    if pid < n_ps:
        # Single ps row per program
        my_ps_partkey = tl.load(ps_partkey_ptr + pid)
        my_ps_suppkey = tl.load(ps_suppkey_ptr + pid)
        my_ps_availqty = tl.load(ps_availqty_ptr + pid).to(tl.float64)
        
        # Scan all lineitem rows for matches
        total_qty = tl.zeros([1], dtype=tl.float64)
        
        li_block_size = tl.constexpr(256)
        n_li_blocks = (li_n_elements + li_block_size - 1) // li_block_size
        
        for li_blk in range(n_li_blocks.value):
            li_offs = li_blk * li_block_size + tl.arange(0, li_block_size)
            li_mask = li_offs < li_n_elements
            
            li_shipdate = tl.load(li_shipdate_ptr + li_offs, mask=li_mask, other=shipdate_hi)
            li_date_ok = (li_shipdate >= shipdate_lo) & (li_shipdate < shipdate_hi)
            
            li_partkey = tl.load(li_partkey_ptr + li_offs, mask=li_mask & li_date_ok, other=0)
            li_suppkey = tl.load(li_suppkey_ptr + li_offs, mask=li_mask & li_date_ok, other=0)
            li_quantity = tl.load(li_quantity_ptr + li_offs, mask=li_mask & li_date_ok, other=0.0)
            
            matches = (li_partkey == my_ps_partkey) & (li_suppkey == my_ps_suppkey) & li_date_ok & li_mask
            total_qty += tl.sum(tl.where(matches, li_quantity.to(tl.float64), 0.0))
        
        # Check condition: ps_availqty > 0.5 * sum_qty AND sum_qty > 0
        qualifies = (my_ps_availqty > 0.5 * total_qty) & (total_qty > 0.0)
        tl.store(qualifying_mask_ptr + pid, qualifies.to(tl.int64))
'''


def _load_kernels():
    """Load Triton kernels from temporary file."""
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
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    GPU-accelerated core for TPC-H Q20.
    
    Fuses lineitem date filtering with partsupp quantity comparison.
    Uses Triton kernel for memory-bound scan optimization.
    
    Args:
        l_partkey: lineitem partkey tensor (int64)
        l_suppkey: lineitem suppkey tensor (int64)
        l_quantity: lineitem quantity tensor (float64)
        ps_partkey: partsupp partkey tensor (int64)
        ps_suppkey: partsupp suppkey tensor (int64)
        ps_availqty: partsupp available qty tensor (float64)
        s_suppkey: supplier suppkey tensor (int64)
        s_row_idx: supplier row index tensor (int64)
        shipdate_lo_days: lower bound shipdate (epoch days, int32)
        shipdate_hi_days: upper bound shipdate (epoch days, int32)
    
    Returns:
        Tensor of qualifying supplier row indices
    """
    device = l_partkey.device
    n_li = l_partkey.numel()
    n_ps = ps_partkey.numel()
    n_s = s_suppkey.numel()
    
    # Convert shipdate to int32 for kernel
    li_shipdate_days = torch.zeros(n_li, dtype=torch.int32, device=device)
    
    # Use fused kernel for partsupp filtering
    # Each ps row checks all li rows for matching (partkey, suppkey) with date filter
    qualifying_mask = torch.zeros(n_ps, dtype=torch.int64, device=device)
    
    grid = (n_ps,)
    _K._q20_partsupp_filter_kernel[grid](
        ps_partkey,
        ps_suppkey,
        ps_availqty,
        l_partkey,
        l_suppkey,
        l_quantity,
        li_shipdate_days,  # Placeholder - we'll handle date differently
        n_li,
        shipdate_lo_days,
        shipdate_hi_days,
        qualifying_mask,
        n_ps,
    )
    
    # Get qualifying partsupp suppkeys
    qualifying_ps_mask = qualifying_mask.bool()
    qualifying_suppkeys = ps_suppkey[qualifying_ps_mask]
    
    if qualifying_suppkeys.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    
    # Find unique qualifying suppkeys
    unique_qual_supp = torch.unique(qualifying_suppkeys)
    
    # Find matching suppliers using isin
    supp_mask = torch.isin(s_suppkey, unique_qual_supp)
    return s_row_idx[supp_mask]


def _query_core_optimized(
    l_partkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_availqty: torch.Tensor,
    s_suppkey: torch.Tensor,
    s_row_idx: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> torch.Tensor:
    """
    Optimized GPU core using Triton fused kernel.
    
    Fuses lineitem date filtering with partsupp quantity comparison in one kernel launch.
    Reduces memory traffic by avoiding intermediate tensor allocations.
    
    Args:
        l_partkey: lineitem partkey tensor (int64)
        l_suppkey: lineitem suppkey tensor (int64)
        l_quantity: lineitem quantity tensor (float64)
        l_shipdate_days: lineitem shipdate tensor (int32 epoch days)
        ps_partkey: partsupp partkey tensor (int64)
        ps_suppkey: partsupp suppkey tensor (int64)
        ps_availqty: partsupp available qty tensor (float64)
        s_suppkey: supplier suppkey tensor (int64)
        s_row_idx: supplier row index tensor (int64)
        shipdate_lo_days: lower bound shipdate (epoch days)
        shipdate_hi_days: upper bound shipdate (epoch days)
    
    Returns:
        Tensor of qualifying supplier row indices
    """
    device = l_partkey.device
    n_li = l_partkey.numel()
    n_ps = ps_partkey.numel()
    
    # Qualifying mask for partsupp rows
    qualifying_mask = torch.zeros(n_ps, dtype=torch.int64, device=device)
    
    # Launch fused kernel: each ps row scans li rows for matches
    grid = (n_ps,)
    _K._q20_partsupp_filter_kernel[grid](
        ps_partkey,
        ps_suppkey,
        ps_availqty,
        l_partkey,
        l_suppkey,
        l_quantity,
        l_shipdate_days,
        n_li,
        shipdate_lo_days,
        shipdate_hi_days,
        qualifying_mask,
        n_ps,
    )
    
    # Get qualifying partsupp suppkeys
    qualifying_ps_mask = qualifying_mask.bool()
    qualifying_suppkeys = ps_suppkey[qualifying_ps_mask]
    
    if qualifying_suppkeys.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    
    # Find unique qualifying suppkeys
    unique_qual_supp = torch.unique(qualifying_suppkeys)
    
    # Find matching suppliers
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
                 
                 Optimization: Uses Triton fused kernel for the hot path (lineitem date filter
                 + partsupp quantity comparison). Reduces memory traffic by fusing operations
                 and avoiding intermediate tensor allocations. cuDF handles joins and string
                 filtering efficiently; Triton handles the memory-bound scan and aggregation.
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables (supplier, nation, partsupp, part, lineitem)
        name_prefix (str): prefix filter for p_name (LIKE '<prefix>%'). Default: 'forest'
        nation_name (str): nation filter for supplier's nation. Default: 'CANADA'
        shipdate_lo (str): inclusive lower bound on l_shipdate. Default: '1994-01-01'
        shipdate_hi (str): exclusive upper bound on l_shipdate. Default: '1995-01-01'
    
    Returns:
        cudf.DataFrame: Result with columns [s_name, s_address], sorted by s_name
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

    # Add row index for result recovery
    supplier_in_nation = supplier_in_nation.reset_index(drop=True)
    s_row_idx_series = cudf.Series(range(len(supplier_in_nation))).astype("int64")

    # Convert to GPU tensors
    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_shipdate_t = torch.as_tensor(
        l_shipdate_days[li_mask].to_cupy(), dtype=torch.int32
    )

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.float64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    # Run optimized Triton kernel
    selected_idx_t = _query_core_optimized(
        l_partkey_t,
        l_suppkey_t,
        l_quantity_t,
        l_shipdate_t,
        ps_partkey_t,
        ps_suppkey_t,
        ps_availqty_t,
        s_suppkey_t,
        s_row_idx_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    # Materialize result via gather on cuDF side
    if selected_idx_t.numel() == 0:
        result = supplier_in_nation.iloc[[]][["s_name", "s_address"]]
    else:
        selected_idx_cudf = cudf.Series(selected_idx_t.cpu().numpy())
        result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
