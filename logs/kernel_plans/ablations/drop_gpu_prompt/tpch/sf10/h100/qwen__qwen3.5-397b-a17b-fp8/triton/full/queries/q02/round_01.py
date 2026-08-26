import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd

# -----------------------------------------------------------------------------
# Triton Kernel Source
# -----------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _segmented_min_kernel(
    offsets_ptr,
    costs_ptr,
    out_mins_ptr,
    n_segments,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_segments:
        return
    
    start = tl.load(offsets_ptr + pid)
    end = tl.load(offsets_ptr + pid + 1)
    
    # Initialize min with a large value
    min_val = 1e20
    
    # Loop over the segment. 
    # Note: Triton loops are compiled, but dynamic bounds require care.
    # For small segments (avg suppliers per part), this is efficient.
    curr = start
    while curr < end:
        val = tl.load(costs_ptr + curr)
        min_val = tl.minimum(min_val, val)
        curr += 1
        
    tl.store(out_mins_ptr + pid, min_val)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
    path = os.path.join(tmpdir, "_q2_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q2_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

def _filter_partsupp_triton(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    valid_partkeys: torch.Tensor,
    valid_suppkeys: torch.Tensor,
) -> torch.Tensor:
    """
    Filters partsupp rows using Triton-accelerated logic for the min-cost subquery.
    1. Filters by valid partkeys and suppkeys (using torch.isin for simplicity on sets).
    2. Computes min(ps_supplycost) per ps_partkey using Triton segmented reduce.
    3. Filters rows where cost == min_cost.
    Returns boolean mask for the original input tensors.
    """
    n = ps_partkey.numel()
    if n == 0:
        return torch.zeros(0, dtype=torch.bool, device=ps_partkey.device)

    # Step 1: Filter by valid keys (iset)
    # torch.isin is optimized on GPU.
    mask_part = torch.isin(ps_partkey, valid_partkeys)
    mask_supp = torch.isin(ps_suppkey, valid_suppkeys)
    mask_valid = mask_part & mask_supp
    
    if not mask_valid.any():
        return mask_valid

    # Extract valid rows
    idx_valid = torch.nonzero(mask_valid, as_tuple=True)[0]
    v_pks = ps_partkey[idx_valid]
    v_costs = ps_supplycost[idx_valid]
    
    # Step 2: Sort by partkey to group segments
    sorted_v_pks, sort_idx = torch.sort(v_pks)
    sorted_v_costs = v_costs[sort_idx]
    
    # Step 3: Identify segments (unique consecutive partkeys)
    unique_pks, counts = torch.unique_consecutive(sorted_v_pks, return_counts=True)
    n_segments = unique_pks.numel()
    
    # Compute offsets for segments
    # offsets[i] is start index of segment i in sorted_v_costs
    offsets = torch.zeros(n_segments + 1, dtype=torch.int64, device=sorted_v_costs.device)
    offsets[1:] = torch.cumsum(counts, dim=0)
    
    # Step 4: Triton Kernel to compute min cost per segment
    out_mins = torch.empty(n_segments, dtype=torch.float64, device=sorted_v_costs.device)
    grid = (n_segments,)
    _K._segmented_min_kernel[grid](
        offsets, sorted_v_costs, out_mins, n_segments,
        BLOCK_SIZE=1024,
    )
    
    # Step 5: Broadcast mins back to row level
    # searchsorted gives the segment index for each row's partkey
    segment_ids = torch.searchsorted(unique_pks, sorted_v_pks)
    mins_per_row = out_mins[segment_ids]
    
    # Step 6: Filter where cost == min_cost
    keep_sorted_mask = (sorted_v_costs == mins_per_row)
    
    # Map back to 'v_pks' order
    keep_v_mask = torch.zeros_like(keep_sorted_mask)
    keep_v_mask[sort_idx] = keep_sorted_mask
    
    # Map back to original 'ps_partkey' order
    final_mask = torch.zeros(n, dtype=torch.bool, device=ps_partkey.device)
    final_mask[idx_valid] = keep_v_mask
    
    return final_mask

def _query_core(
    ps_partkey: torch.Tensor,
    ps_suppkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    valid_partkeys: torch.Tensor,
    valid_suppkeys: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    """
    Optimized core using Triton for the min-cost aggregation and filter.
    Returns indices of rows to keep.
    """
    mask = _filter_partsupp_triton(
        ps_partkey, ps_suppkey, ps_supplycost,
        valid_partkeys, valid_suppkeys
    )
    idx = torch.nonzero(mask, as_tuple=True)[0]
    
    # We return indices; the caller will handle sorting/limit on the joined result
    # However, to match reference signature concept (returning indices for top-k),
    # we just return the filtered indices here. The sorting happens in run_query 
    # after joining dimension tables (strings).
    return idx

# -----------------------------------------------------------------------------
# Main Query Function
# -----------------------------------------------------------------------------

def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment
        FROM part, supplier, partsupp, nation, region
        WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 15
          AND p_type LIKE '%BRASS' AND s_nationkey = n_nationkey
          AND n_regionkey = r_regionkey AND r_name = 'EUROPE'
          AND ps_supplycost = (SELECT min(ps_supplycost) FROM partsupp, supplier, nation, region
                               WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
                                 AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
                                 AND r_name = 'EUROPE')
        ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
        LIMIT 100;
    Description: TPC-H Q2. Optimized hybrid pipeline: cuDF for dimension filtering and final join/sort, 
                 Triton for the heavy partsupp min-cost aggregation and filtering (hot path).
                 This avoids materializing the full 8M-row join before filtering.
    Params:
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of rows to return.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # 1. Filter Dimensions (cuDF)
    # Region
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region.loc[region_mask, "r_regionkey"].to_cupy()
    
    # Nation
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)]
    eu_nation_keys = nation_eu["n_nationkey"].to_cupy()
    # Keep nation info for final join
    df_nation_eu = nation_eu[["n_nationkey", "n_name"]].reset_index(drop=True)
    
    # Supplier
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)]
    eu_supp_keys = supp_eu["s_suppkey"].to_cupy()
    # Keep supplier info for final join
    df_supp_eu = supp_eu[["s_suppkey", "s_name", "s_address", "s_phone", "s_acctbal", "s_comment", "s_nationkey"]].reset_index(drop=True)
    
    # Part
    parts_f = df_part[(df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))]
    eu_part_keys = parts_f["p_partkey"].to_cupy()
    # Keep part info
    df_part_f = parts_f[["p_partkey", "p_mfgr"]].reset_index(drop=True)

    # 2. Prepare Partsupp Tensors (GPU)
    # We only need ps_partkey, ps_suppkey, ps_supplycost for the Triton filter
    ps_pks = torch.as_tensor(df_partsupp["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_sks = torch.as_tensor(df_partsupp["ps_suppkey"].to_cupy(), dtype=torch.int64)
    ps_costs = torch.as_tensor(df_partsupp["ps_supplycost"].to_cupy(), dtype=torch.float64)
    
    valid_pks = torch.as_tensor(eu_part_keys, dtype=torch.int64)
    valid_sks = torch.as_tensor(eu_supp_keys, dtype=torch.int64)

    # 3. Triton Filter (Hot Path)
    if ps_pks.numel() > 0 and valid_pks.numel() > 0 and valid_sks.numel() > 0:
        keep_idx = _query_core(ps_pks, ps_sks, ps_costs, valid_pks, valid_sks, limit)
    else:
        keep_idx = torch.empty(0, dtype=torch.int64, device=ps_pks.device)

    # 4. Reconstruct Filtered Partsupp (cuDF)
    if keep_idx.numel() == 0:
        # Return empty frame with correct schema
        return cudf.DataFrame({
            "s_acctbal": [], "s_name": [], "n_name": [], "p_partkey": [],
            "p_mfgr": [], "s_address": [], "s_phone": [], "s_comment": []
        })
    
    # Gather filtered rows from original partsupp
    # We need ps_partkey and ps_suppkey to join back
    df_ps_filtered = df_partsupp.iloc[keep_idx.cpu().numpy()][["ps_partkey", "ps_suppkey"]].reset_index(drop=True)
    
    # 5. Join with Dimensions (cuDF)
    # Join Part
    df_res = df_ps_filtered.merge(df_part_f, on="p_partkey", how="inner")
    # Join Supplier
    df_res = df_res.merge(df_supp_eu, on="ps_suppkey", how="inner")
    # Join Nation
    df_res = df_res.merge(df_nation_eu, on="n_nationkey", how="inner")
    
    # 6. Project and Sort
    final = df_res[["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"]]
    
    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    
    # 7. Limit
    final = final.iloc[:limit].reset_index(drop=True)
    
    return final
