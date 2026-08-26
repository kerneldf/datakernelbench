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
def _topk_scan_kernel(
    acctbal_ptr,
    partkey_ptr,
    idx_ptr,
    out_vals_ptr,
    out_keys_ptr,
    out_idx_ptr,
    n_elements,
    K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Block-level top-K scan. Each block processes BLOCK_SIZE elements
    and outputs K best candidates (by acctbal DESC, partkey ASC).
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    
    # Initialize top-K buffer with -inf values
    buf_vals = tl.full([K], -1e30, dtype=tl.float64)
    buf_keys = tl.full([K], 2147483647, dtype=tl.int64)
    buf_idx = tl.full([K], -1, dtype=tl.int64)
    
    # Process each element in the block
    for i in tl.static_range(BLOCK_SIZE):
        offset = block_start + i
        mask = offset < n_elements
        
        v = tl.load(acctbal_ptr + offset, mask=mask, other=-1e30)
        pk = tl.load(partkey_ptr + offset, mask=mask, other=2147483647)
        idx = tl.load(idx_ptr + offset, mask=mask, other=-1)
        
        # Only process valid elements (mask=True and idx>=0)
        is_valid = mask & (idx >= 0)
        
        # Find insertion position
        rank = 0
        for j in tl.static_range(K):
            buf_v = tl.view(buf_vals, (K,))[j]
            buf_pk = tl.view(buf_keys, (K,))[j]
            # Current is better if: v > buf_v OR (v == buf_v AND pk < buf_pk)
            is_better = (v > buf_v) | ((v == buf_v) & (pk < buf_pk))
            rank += is_better
        
        # Insert if rank < K and element is valid
        if rank < K and is_valid:
            for j in tl.static_range(K):
                old_v = tl.view(buf_vals, (K,))[j]
                old_pk = tl.view(buf_keys, (K,))[j]
                old_idx = tl.view(buf_idx, (K,))[j]
                
                if j >= rank and j + 1 < K:
                    buf_vals = tl.static_store(buf_vals, j + 1, old_v)
                    buf_keys = tl.static_store(buf_keys, j + 1, old_pk)
                    buf_idx = tl.static_store(buf_idx, j + 1, old_idx)
            
            buf_vals = tl.static_store(buf_vals, rank, v)
            buf_keys = tl.static_store(buf_keys, rank, pk)
            buf_idx = tl.static_store(buf_idx, rank, idx)
    
    out_offs = pid * K + tl.arange(0, K)
    tl.store(out_vals_ptr + out_offs, buf_vals)
    tl.store(out_keys_ptr + out_offs, buf_keys)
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
    Selects top-K indices using Triton block scan + torch final selection.
    """
    n = s_acctbal.shape[0]
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=s_acctbal.device)
    
    BLOCK_SIZE = 2048
    K_BUFFER = min(512, max(limit * 5, 256))
    num_blocks = triton.cdiv(n, BLOCK_SIZE)
    
    out_vals = torch.empty((num_blocks, K_BUFFER), dtype=torch.float64, device=s_acctbal.device)
    out_keys = torch.empty((num_blocks, K_BUFFER), dtype=torch.int64, device=s_acctbal.device)
    out_idx = torch.empty((num_blocks, K_BUFFER), dtype=torch.int64, device=s_acctbal.device)
    
    _K._topk_scan_kernel[(num_blocks,)](
        s_acctbal,
        p_partkey,
        torch.arange(n, dtype=torch.int64, device=s_acctbal.device),
        out_vals,
        out_keys,
        out_idx,
        n,
        K=K_BUFFER,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    flat_idx = out_idx.view(-1)
    valid_mask = flat_idx >= 0
    candidate_idx = flat_idx[valid_mask]
    
    if candidate_idx.shape[0] == 0:
        return torch.empty(0, dtype=torch.int64, device=s_acctbal.device)
    
    cand_acctbal = s_acctbal[candidate_idx]
    cand_partkey = p_partkey[candidate_idx]
    
    scale = 1e10
    offset = 1e6
    combined = (cand_acctbal + offset) * scale - cand_partkey.to(torch.float64)
    
    k = min(limit, candidate_idx.shape[0])
    _, topk_pos = torch.topk(combined, k, largest=True, sorted=True)
    
    return candidate_idx[topk_pos]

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
    Description: TPC-H Q2. cuDF for joins/strings, Triton for block-level top-K scan.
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

    # Triton top-K
    s_acctbal_t = torch.as_tensor(result["s_acctbal"].to_cupy(), dtype=torch.float64)
    p_partkey_t = torch.as_tensor(result["p_partkey"].to_cupy(), dtype=torch.int64)
    
    buffer_limit = min(limit * 10, len(result))
    idx_t = _query_core(s_acctbal_t, p_partkey_t, buffer_limit)
    
    if idx_t.shape[0] == 0:
        return cudf.DataFrame(columns=["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"])
    
    # Slice and final sort
    final = result.iloc[idx_t.cpu().numpy()].reset_index(drop=True)
    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    
    # Project columns
    output_cols = ["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"]
    final = final[output_cols].iloc[:limit].reset_index(drop=True)
    
    return final
