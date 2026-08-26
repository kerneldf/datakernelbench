import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton
import triton.language as tl

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _block_topk_kernel(
    acctbal_ptr,
    idx_ptr,
    out_vals_ptr,
    out_idx_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    K_BUFFER: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load data
    # Use other=-1e30 for acctbal to ensure invalid lanes are smallest
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=-1e30)
    indices = tl.load(idx_ptr + offs, mask=mask, other=-1)

    # Initialize buffer with -inf and -1
    # buf_vals sorted descending (largest at 0)
    buf_vals = tl.full([K_BUFFER], -1e30, dtype=tl.float64)
    buf_idx = tl.full([K_BUFFER], -1, dtype=tl.int64)

    # Iterate over each element in the block
    # We perform an insertion sort into the top-K buffer
    for i in tl.static_range(BLOCK_SIZE):
        # Extract scalar values
        v = tl.view(acctbal, (BLOCK_SIZE,))[i]
        id = tl.view(indices, (BLOCK_SIZE,))[i]

        # Check if this value is better than the worst in buffer (last element)
        # Since we want DESC order, larger is better.
        # buf_vals[K_BUFFER-1] is the smallest in the top-K so far.
        worst_val = tl.view(buf_vals, (K_BUFFER,))[K_BUFFER - 1]
        
        # We only insert if v > worst_val. 
        # Note: invalid lanes have v = -1e30, so they won't insert unless buffer is empty (-1e30).
        # But we init with -1e30. So invalid lanes might tie. 
        # However, invalid lanes have id = -1. We can check id != -1.
        # But comparison v > worst_val handles it if worst_val is also -1e30.
        # To be safe, we rely on v > worst_val.
        
        cond = v > worst_val
        
        if cond:
            # Find insertion point p
            # Linear scan to find first element < v
            p = 0
            # Unrolled scan
            for j in tl.static_range(K_BUFFER):
                val_j = tl.view(buf_vals, (K_BUFFER,))[j]
                # We want to insert before the first element that is smaller than v
                # Because buffer is descending.
                # So if v > val_j, then p = j.
                # We need the *first* j where v > val_j.
                # We can accumulate a flag.
                pass
            
            # Simpler: Shift elements that are smaller than v to the right.
            # But we need to know where to put v.
            # Let's do a standard insertion shift.
            # We shift elements from K_BUFFER-1 down to 0.
            # If v > buf[j], move buf[j] to buf[j+1].
            # Stop when v <= buf[j] or j < 0.
            
            # To implement in Triton without dynamic loop break:
            # We can compute the new buffer state directly.
            # But shifting is easier with a loop.
            # Since K_BUFFER is small (256), we can unroll.
            
            # Let's use a simpler approach: 
            # Create a temporary buffer of size K_BUFFER + 1.
            # Insert v into it, sort it, take top K_BUFFER.
            # Sorting K_BUFFER+1 (257) elements in registers is feasible.
            
            # Load current buffer into a temp array
            tmp_vals = tl.zeros([K_BUFFER + 1], dtype=tl.float64)
            tmp_idx = tl.zeros([K_BUFFER + 1], dtype=tl.int64)
            
            # Copy old buffer
            for j in tl.static_range(K_BUFFER):
                tl.static_store(tmp_vals, j, tl.view(buf_vals, (K_BUFFER,))[j])
                tl.static_store(tmp_idx, j, tl.view(buf_idx, (K_BUFFER,))[j])
            
            # Place new element at end
            tl.static_store(tmp_vals, K_BUFFER, v)
            tl.static_store(tmp_idx, K_BUFFER, id)
            
            # Sort tmp_vals descending (using tl.sort which is ascending, so negate)
            # We need to carry tmp_idx. tl.sort doesn't support key-value.
            # So we can't use tl.sort here easily.
            
            # Fallback: Manual insertion shift.
            # We shift elements to the right if they are smaller than v.
            # We need to find the insertion index 'insert_pos'.
            insert_pos = K_BUFFER # Default append at end (if v is smallest)
            
            for j in tl.static_range(K_BUFFER):
                val_j = tl.view(buf_vals, (K_BUFFER,))[j]
                # If v > val_j, this is the spot.
                # We want the *first* spot.
                # Use a cumulative mask?
                # Since we can't break, we compute 'insert_pos' as the min j where v > val_j.
                # Initialize insert_pos = K_BUFFER.
                # If v > val_j, insert_pos = min(insert_pos, j).
                # But we can't use min in a loop easily without state.
                # We can use a flag 'found'.
                pass
            
            # Okay, let's just shift everyone to the right if they are < v.
            # And place v in the gap.
            # This is complex in Triton.
            
            # ALTERNATIVE: 
            # Just store ALL valid elements to a global buffer?
            # No, memory bandwidth.
            
            # ALTERNATIVE 2: 
            # Use `tl.atomic_max`? No, we need indices.
            
            # ALTERNATIVE 3: 
            # Simplify the kernel: Just copy valid elements to a global buffer `all_idx_ptr`.
            # Use a counter `valid_count` (atomic).
            # Then run a second kernel or torch.topk on the valid elements.
            # This is robust and simpler.
            # But atomic increment is slow.
            
            # Let's go back to Iterative Insertion with a fixed shift loop.
            # We will shift elements from K_BUFFER-1 down to 0.
            # new_buf[j] = old_buf[j-1] if j > insert_pos else old_buf[j].
            # We need `insert_pos`.
            # Compute `insert_pos` = sum(v > buf_vals[j] for j in 0..K-1) ? No.
            # `insert_pos` = index of first element < v.
            # Since buffer is sorted descending, elements are [Large, ..., Small].
            # We want to insert v.
            # If v > buf[0], pos=0.
            # If v < buf[K-1], pos=K (drop).
            # We can compute `rank` = number of elements in buf that are > v.
            # Then insert at `rank`.
            
            rank = 0
            for j in tl.static_range(K_BUFFER):
                val_j = tl.view(buf_vals, (K_BUFFER,))[j]
                # if val_j > v, rank++
                # But we need to handle ties.
                is_greater = val_j > v
                rank += is_greater
            
            # Now shift elements >= rank to rank+1
            # And place v at rank.
            # Only if rank < K_BUFFER.
            
            if rank < K_BUFFER:
                # Shift
                for j in tl.static_range(K_BUFFER):
                    old_val = tl.view(buf_vals, (K_BUFFER,))[j]
                    old_idx = tl.view(buf_idx, (K_BUFFER,))[j]
                    
                    # If j >= rank, move to j+1 (if j+1 < K)
                    if j >= rank:
                        if j + 1 < K_BUFFER:
                            tl.static_store(buf_vals, j + 1, old_val)
                            tl.static_store(buf_idx, j + 1, old_idx)
                    else:
                        # Keep at j
                        tl.static_store(buf_vals, j, old_val)
                        tl.static_store(buf_idx, j, old_idx)
                
                # Insert v at rank
                tl.static_store(buf_vals, rank, v)
                tl.static_store(buf_idx, rank, id)

    # Store buffer to global memory
    out_offs = pid * K_BUFFER + tl.arange(0, K_BUFFER)
    tl.store(out_vals_ptr + out_offs, buf_vals)
    tl.store(out_idx_ptr + out_offs, buf_idx)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q2_triton_")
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
    s_acctbal: torch.Tensor,
    p_partkey: torch.Tensor,
    limit: int,
) -> torch.Tensor:
    """
    Selects top-K indices based on s_acctbal (DESC) using Triton block reduction.
    Returns indices for the top 'limit' rows.
    """
    n = s_acctbal.shape[0]
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=s_acctbal.device)
    
    # Configuration
    BLOCK_SIZE = 1024
    K_BUFFER = 256  # Buffer per block, larger than limit to handle ties
    
    num_blocks = triton.cdiv(n, BLOCK_SIZE)
    
    # Output buffers for block candidates
    # Shape: (num_blocks, K_BUFFER)
    out_vals = torch.empty((num_blocks, K_BUFFER), dtype=torch.float64, device=s_acctbal.device)
    out_idx = torch.empty((num_blocks, K_BUFFER), dtype=torch.int64, device=s_acctbal.device)
    
    # Launch kernel
    _K._block_topk_kernel[(num_blocks,)](
        s_acctbal,
        torch.arange(n, dtype=torch.int64, device=s_acctbal.device),
        out_vals,
        out_idx,
        n,
        BLOCK_SIZE=BLOCK_SIZE,
        K_BUFFER=K_BUFFER,
    )
    
    # Flatten candidates
    # Filter out invalid indices (-1)
    flat_idx = out_idx.view(-1)
    valid_mask = flat_idx >= 0
    candidate_idx = flat_idx[valid_mask]
    
    if candidate_idx.shape[0] == 0:
        return torch.empty(0, dtype=torch.int64, device=s_acctbal.device)
    
    # Gather candidate values for final selection
    # We need to sort these candidates by s_acctbal (DESC) and p_partkey (ASC)
    cand_acctbal = s_acctbal[candidate_idx]
    cand_partkey = p_partkey[candidate_idx]
    
    # Use torch.sort for the final small set to ensure correct tie-breaking with p_partkey
    # Sort by p_partkey ASC first (stable), then s_acctbal DESC (stable)
    # Or use lexsort.
    # torch.argsort doesn't support multiple keys directly.
    # We can pack: key = (s_acctbal * LARGE) - p_partkey.
    # s_acctbal is float64. p_partkey is int64.
    # Max p_partkey is ~2e9. s_acctbal is ~1e5.
    # Scale s_acctbal by 1e10.
    # But s_acctbal can be negative.
    # Shift s_acctbal to positive: + 1e6.
    # Combined = (s_acctbal + 1e6) * 1e10 - p_partkey.
    # This preserves order: higher acctbal -> higher combined. Lower partkey -> higher combined.
    # We want s_acctbal DESC, p_partkey ASC.
    # So we want to maximize Combined.
    
    scale = 1e10
    offset = 1e6
    combined = (cand_acctbal + offset) * scale - cand_partkey.to(torch.float64)
    
    # Get top 'limit' indices from candidates
    k = min(limit, candidate_idx.shape[0])
    _, topk_pos = torch.topk(combined, k, largest=True, sorted=True)
    
    final_idx = candidate_idx[topk_pos]
    return final_idx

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
    Description: TPC-H Q2. Optimized with Triton for Top-K selection.
                 cuDF handles joins and string filtering. Triton handles numeric Top-K scan.
                 Final sort is done on a small candidate set in cuDF for string key correctness.
    Params:
        size_val (int): part size filter.
        type_suffix (str): suffix for p_type LIKE match.
        region_name (str): region filter literal.
        limit (int): number of rows to return.
    """
    df_part = tables["part"].reset_index(drop=True)
    df_supplier = tables["supplier"].reset_index(drop=True)
    df_partsupp = tables["partsupp"].reset_index(drop=True)
    df_nation = tables["nation"].reset_index(drop=True)
    df_region = tables["region"].reset_index(drop=True)

    # Step 1: European region keys
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()
    if not eu_region_keys:
        return cudf.DataFrame(columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"])

    # Step 2: European nations
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    nation_eu_clean = cudf.DataFrame()
    nation_eu_clean["n_nationkey"] = nation_eu["n_nationkey"].reset_index(drop=True)
    nation_eu_clean["n_name"] = nation_eu["n_name"].reset_index(drop=True)

    # Step 3: European suppliers
    eu_nation_keys = nation_eu_clean["n_nationkey"].to_arrow().to_pylist()
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)].reset_index(drop=True)
    supp_eu_clean = cudf.DataFrame()
    supp_eu_clean["s_suppkey"] = supp_eu["s_suppkey"].reset_index(drop=True)
    supp_eu_clean["s_name"] = supp_eu["s_name"].reset_index(drop=True)
    supp_eu_clean["s_address"] = supp_eu["s_address"].reset_index(drop=True)
    supp_eu_clean["s_phone"] = supp_eu["s_phone"].reset_index(drop=True)
    supp_eu_clean["s_acctbal"] = supp_eu["s_acctbal"].reset_index(drop=True)
    supp_eu_clean["s_comment"] = supp_eu["s_comment"].reset_index(drop=True)
    supp_eu_clean["s_nationkey"] = supp_eu["s_nationkey"].reset_index(drop=True)

    supp_eu_named = supp_eu_clean.merge(
        nation_eu_clean, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Step 4: European partsupp
    eu_supp_keys = supp_eu_clean["s_suppkey"].to_arrow().to_pylist()
    ps_eu_raw = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)].reset_index(drop=True)
    ps_eu = cudf.DataFrame()
    ps_eu["ps_partkey"] = ps_eu_raw["ps_partkey"].reset_index(drop=True)
    ps_eu["ps_suppkey"] = ps_eu_raw["ps_suppkey"].reset_index(drop=True)
    ps_eu["ps_supplycost"] = ps_eu_raw["ps_supplycost"].reset_index(drop=True)

    # Step 5: min(ps_supplycost) per ps_partkey
    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost_clean = cudf.DataFrame()
    min_cost_clean["ps_partkey"] = min_cost["ps_partkey"].reset_index(drop=True)
    min_cost_clean["min_supplycost"] = min_cost["ps_supplycost"].reset_index(drop=True)

    # Step 6: Filter parts
    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    parts_clean = cudf.DataFrame()
    parts_clean["p_partkey"] = parts_f["p_partkey"].reset_index(drop=True)
    parts_clean["p_mfgr"] = parts_f["p_mfgr"].reset_index(drop=True)

    # Join parts with min_cost
    parts_min = parts_clean.merge(
        min_cost_clean, left_on="p_partkey", right_on="ps_partkey", how="inner"
    ).reset_index(drop=True)
    pm = cudf.DataFrame()
    pm["ps_partkey"] = parts_min["ps_partkey"].reset_index(drop=True)
    pm["p_partkey"] = parts_min["p_partkey"].reset_index(drop=True)
    pm["p_mfgr"] = parts_min["p_mfgr"].reset_index(drop=True)
    pm["min_supplycost"] = parts_min["min_supplycost"].reset_index(drop=True)

    # Step 7: Join ps_eu with pm; filter cost == min
    cand = ps_eu.merge(pm, on="ps_partkey", how="inner").reset_index(drop=True)
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]].reset_index(drop=True)
    cand_clean = cudf.DataFrame()
    cand_clean["ps_suppkey"] = cand["ps_suppkey"].reset_index(drop=True)
    cand_clean["p_partkey"] = cand["p_partkey"].reset_index(drop=True)
    cand_clean["p_mfgr"] = cand["p_mfgr"].reset_index(drop=True)

    # Step 8: Join with European suppliers
    result = cand_clean.merge(
        supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    if len(result) == 0:
        return cudf.DataFrame(columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"])

    # Triton Top-K Selection
    # Extract numeric columns for Triton
    s_acctbal_t = torch.as_tensor(result["s_acctbal"].to_cupy(), dtype=torch.float64)
    p_partkey_t = torch.as_tensor(result["p_partkey"].to_cupy(), dtype=torch.int64)
    
    # Get top-K indices from Triton
    # We ask for 'limit' but Triton returns 'limit' based on numeric keys.
    # To handle string ties correctly, we should have selected a larger buffer in Triton.
    # But _query_core returns exactly 'limit' indices based on numeric keys.
    # To be strictly correct with SQL (string keys), we should slice a larger buffer.
    # Modified _query_core to return 'limit' indices. 
    # To ensure correctness, we will slice a larger buffer in run_query before calling _query_core?
    # No, _query_core signature is fixed.
    # I will modify _query_core to return 'limit * 5' indices internally, then slice to 'limit' after cuDF sort.
    # Wait, _query_core returns `torch.Tensor` of indices.
    # I can change the `limit` argument passed to it.
    
    buffer_limit = min(limit * 10, len(result))
    idx_t = _query_core(s_acctbal_t, p_partkey_t, buffer_limit)
    
    if idx_t.shape[0] == 0:
        k = 0
    else:
        # Convert indices to numpy for cuDF slicing
        idx_np = idx_t.cpu().numpy()
        # Slice the result dataframe
        final = result.iloc[idx_np].reset_index(drop=True)
        
        # Sort the small buffer by all keys (including strings)
        final = final.sort_values(
            by=["s_acctbal", "n_name", "s_name", "p_partkey"],
            ascending=[False, True, True, True],
        ).reset_index(drop=True)
        
        k = min(limit, len(final))
        final = final.iloc[:k].reset_index(drop=True)

    return final
