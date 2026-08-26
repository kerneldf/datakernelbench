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
def _q20_agg_kernel(
    li_group_ptr,
    li_quantity_ptr,
    out_ptr,
    n_elements,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Aggregate quantities by group ID using atomic add.
    Each element adds its quantity to out_ptr[group_id].
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    group_id = tl.load(li_group_ptr + offs, mask=mask, other=0)
    quantity = tl.load(li_quantity_ptr + offs, mask=mask, other=0.0)
    
    # Atomic add to the group's accumulator
    tl.atomic_add(out_ptr + group_id, quantity, sem="relaxed")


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
def _q20_filter_kernel(
    ps_group_ptr,
    ps_availqty_ptr,
    agg_sum_ptr,
    qualifying_mask_ptr,
    n_ps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    For each partsupp row, check if ps_availqty > 0.5 * aggregated_sum.
    ps_group_ptr contains the group ID for each ps row (from unique pairs).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ps
    
    group_id = tl.load(ps_group_ptr + offs, mask=mask, other=0)
    ps_availqty = tl.load(ps_availqty_ptr + offs, mask=mask, other=0.0)
    agg_sum = tl.load(agg_sum_ptr + group_id, mask=mask, other=0.0)
    
    # Condition: ps_availqty > 0.5 * sum_qty AND sum_qty > 0
    qualifies = (ps_availqty > 0.5 * agg_sum) & (agg_sum > 0.0)
    tl.store(qualifying_mask_ptr + offs, qualifies.to(tl.int64), mask=mask)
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
) -> torch.Tensor:
    """
    GPU-accelerated core for TPC-H Q20 using Triton fused kernels.
    
    Approach:
    1. Create composite keys (partkey, suppkey) for both lineitem and partsupp
    2. Use torch.unique to assign consistent group IDs across both sets
    3. Use Triton kernel to aggregate l_quantity by group ID
    4. Use Triton kernel to filter partsupp rows where ps_availqty > 0.5 * sum_qty
    5. Match qualifying suppkeys against supplier table
    
    This fuses the aggregation and filtering into efficient Triton kernels,
    reducing memory traffic compared to multiple cuDF operations.
    
    Args:
        l_partkey: lineitem partkey tensor (int64)
        l_suppkey: lineitem suppkey tensor (int64)
        l_quantity: lineitem quantity tensor (float64)
        ps_partkey: partsupp partkey tensor (int64)
        ps_suppkey: partsupp suppkey tensor (int64)
        ps_availqty: partsupp available qty tensor (float64)
        s_suppkey: supplier suppkey tensor (int64)
        s_row_idx: supplier row index tensor (int64)
    
    Returns:
        Tensor of qualifying supplier row indices
    """
    device = l_partkey.device
    
    # Create composite keys for unique grouping
    ps_pair = torch.stack([ps_partkey, ps_suppkey], dim=1)  # [Nps, 2]
    li_pair = torch.stack([l_partkey, l_suppkey], dim=1)    # [Nli, 2]
    
    # Concatenate to assign consistent group ids across both sets
    all_pairs = torch.cat([ps_pair, li_pair], dim=0)
    unique_pairs, inverse = torch.unique(all_pairs, dim=0, return_inverse=True)
    Nps = ps_pair.shape[0]
    ps_group = inverse[:Nps]
    li_group = inverse[Nps:]
    
    # Aggregate l_quantity per group using Triton kernel
    num_groups = unique_pairs.shape[0]
    sum_qty = torch.zeros(num_groups, dtype=torch.float64, device=device)
    
    n_li = li_group.numel()
    grid = lambda meta: (triton.cdiv(n_li, meta["BLOCK_SIZE"]),)
    _K._q20_agg_kernel[grid](
        li_group,
        l_quantity,
        sum_qty,
        n_li,
        num_groups,
    )
    
    # Filter partsupp rows using Triton kernel
    qualifying_mask = torch.zeros(Nps, dtype=torch.int64, device=device)
    n_ps = ps_group.numel()
    grid = lambda meta: (triton.cdiv(n_ps, meta["BLOCK_SIZE"]),)
    _K._q20_filter_kernel[grid](
        ps_group,
        ps_availqty,
        sum_qty,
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
                 
                 Optimization: Uses Triton fused kernels for aggregation and filtering.
                 cuDF handles joins and string filtering; Triton handles the memory-bound
                 scan and aggregation with fewer kernel launches and reduced HBM traffic.
    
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

    ps_partkey_t = torch.as_tensor(filtered_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_suppkey_t = torch.as_tensor(filtered_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_availqty_t = torch.as_tensor(filtered_partsupp["ps_availqty"].to_cupy(), dtype=torch.float64)

    s_suppkey_t = torch.as_tensor(supplier_in_nation["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_row_idx_t = torch.as_tensor(s_row_idx_series.to_cupy(), dtype=torch.int64)

    # Run Triton-optimized core
    selected_idx_t = _query_core(
        l_partkey_t,
        l_suppkey_t,
        l_quantity_t,
        ps_partkey_t,
        ps_suppkey_t,
        ps_availqty_t,
        s_suppkey_t,
        s_row_idx_t,
    )

    # Materialize result via gather on cuDF side
    if selected_idx_t.numel() == 0:
        result = supplier_in_nation.iloc[[]][["s_name", "s_address"]]
    else:
        selected_idx_cudf = cudf.Series(selected_idx_t.cpu().numpy())
        result = supplier_in_nation.iloc[selected_idx_cudf.to_pandas().tolist()][["s_name", "s_address"]]
    
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
