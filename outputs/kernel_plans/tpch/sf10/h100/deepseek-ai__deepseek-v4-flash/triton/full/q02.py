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
    reset_to_zero=["min_out_ptr"],
)
@triton.jit
def _min_cost_kernel(
    partkey_ptr, supplycost_ptr, min_out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    pk = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    sc = tl.load(supplycost_ptr + offs, mask=mask, other=1e308)
    
    tl.atomic_min(min_out_ptr + pk, sc, mask=mask)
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

def _launch_min_cost(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    max_partkey: int,
) -> torch.Tensor:
    n = ps_partkey.shape[0]
    min_cost_out = torch.full((max_partkey + 1,), float('inf'), dtype=torch.float64, device=ps_partkey.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._min_cost_kernel[grid](
        ps_partkey, ps_supplycost, min_cost_out, n,
    )
    return min_cost_out

def run_query(
    tables: dict[str, cudf.DataFrame],
    size_val: int = 15,
    type_suffix: str = "BRASS",
    region_name: str = "EUROPE",
    limit: int = 100,
) -> cudf.DataFrame:
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # Filter region and get European nation keys
    eu_region_keys = df_region.loc[df_region["r_name"] == region_name, "r_regionkey"].to_arrow().to_pylist()
    
    # Filter nations and suppliers
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)]
    eu_nation_keys = nation_eu["n_nationkey"].to_arrow().to_pylist()
    
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)]
    
    # Get European supplier keys
    eu_supp_keys = supp_eu["s_suppkey"].to_arrow().to_pylist()
    
    # Filter partsupp
    ps_eu = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)]
    
    # Compute min supply cost using cuDF groupby (fast on GPU)
    min_cost = ps_eu.groupby("ps_partkey")["ps_supplycost"].min().reset_index()
    min_cost.columns = ["ps_partkey", "min_supplycost"]
    
    # Filter parts by size and type
    parts_f = df_part[(df_part["p_size"] == size_val) & (df_part["p_type"].str.endswith(type_suffix))]
    
    # Join parts with min_cost
    parts_min = parts_f.merge(min_cost, left_on="p_partkey", right_on="ps_partkey", how="inner")
    
    # Find matching supply costs
    cand = ps_eu.merge(parts_min[["ps_partkey", "p_partkey", "p_mfgr", "min_supplycost"]], on="ps_partkey", how="inner")
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]]
    
    # Join with suppliers and nations
    result = cand.merge(supp_eu, left_on="ps_suppkey", right_on="s_suppkey", how="inner")
    result = result.merge(nation_eu[["n_nationkey", "n_name"]], left_on="s_nationkey", right_on="n_nationkey", how="inner")
    
    # Select and order output columns
    final = result[["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"]]
    final = final.sort_values(["s_acctbal", "n_name", "s_name", "p_partkey"], 
                             ascending=[False, True, True, True]).head(limit)
    final = final.reset_index(drop=True)
    
    return final
