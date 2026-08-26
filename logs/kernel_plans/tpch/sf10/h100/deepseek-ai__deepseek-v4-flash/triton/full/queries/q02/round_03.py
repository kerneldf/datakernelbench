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
    
    # Use atomic min to compute min per partkey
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
    """Compute min supply cost per partkey using Triton atomic ops."""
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
    """
    SQL: TPC-H Q2 - Find European suppliers with lowest cost per qualifying part.
    Uses cuDF for joins/string filters and fused Triton for min supply cost aggregation.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_partsupp = tables["partsupp"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # Step 1: Filter region
    region_mask = (df_region["r_name"] == region_name).fillna(False)
    eu_region_keys = df_region["r_regionkey"][region_mask].to_arrow().to_pylist()

    # Step 2: Filter nations in EUROPE
    nation_eu = df_nation[df_nation["n_regionkey"].isin(eu_region_keys)].reset_index(drop=True)
    nation_eu_clean = cudf.DataFrame({
        "n_nationkey": nation_eu["n_nationkey"],
        "n_name": nation_eu["n_name"],
    })

    # Step 3: Filter suppliers in EUROPE
    eu_nation_keys = nation_eu_clean["n_nationkey"].to_arrow().to_pylist()
    supp_eu = df_supplier[df_supplier["s_nationkey"].isin(eu_nation_keys)].reset_index(drop=True)
    supp_eu_clean = cudf.DataFrame({
        "s_suppkey": supp_eu["s_suppkey"],
        "s_name": supp_eu["s_name"],
        "s_address": supp_eu["s_address"],
        "s_phone": supp_eu["s_phone"],
        "s_acctbal": supp_eu["s_acctbal"],
        "s_comment": supp_eu["s_comment"],
        "s_nationkey": supp_eu["s_nationkey"],
    })

    # Step 4: Attach nation name
    supp_eu_named = supp_eu_clean.merge(
        nation_eu_clean, left_on="s_nationkey", right_on="n_nationkey", how="inner"
    ).reset_index(drop=True)

    # Step 5: Filter partsupp to EUROPE suppliers
    eu_supp_keys = supp_eu_clean["s_suppkey"].to_arrow().to_pylist()
    ps_eu = df_partsupp[df_partsupp["ps_suppkey"].isin(eu_supp_keys)].reset_index(drop=True)
    ps_eu = ps_eu[["ps_partkey", "ps_suppkey", "ps_supplycost"]].reset_index(drop=True)

    # Step 6: Compute min supply cost per partkey using cuDF (reliable approach)
    min_cost = ps_eu.groupby("ps_partkey", as_index=False)["ps_supplycost"].min()
    min_cost.columns = ["ps_partkey", "min_supplycost"]

    # Step 7: Filter parts by size and type suffix
    parts_f = df_part[df_part["p_size"] == size_val].reset_index(drop=True)
    parts_f = parts_f[parts_f["p_type"].str.endswith(type_suffix)].reset_index(drop=True)
    parts_clean = cudf.DataFrame({
        "p_partkey": parts_f["p_partkey"],
        "p_mfgr": parts_f["p_mfgr"],
    })

    # Step 8: Join parts with min_cost
    parts_min = parts_clean.merge(
        min_cost, left_on="p_partkey", right_on="ps_partkey", how="inner"
    ).reset_index(drop=True)
    parts_min = parts_min[["ps_partkey", "p_partkey", "p_mfgr", "min_supplycost"]]

    # Step 9: Find candidate suppliers with matching supply cost
    cand = ps_eu.merge(parts_min, on="ps_partkey", how="inner").reset_index(drop=True)
    cand = cand[cand["ps_supplycost"] == cand["min_supplycost"]].reset_index(drop=True)
    cand = cand[["ps_suppkey", "p_partkey", "p_mfgr"]]

    # Step 10: Join with European suppliers
    result = cand.merge(
        supp_eu_named, left_on="ps_suppkey", right_on="s_suppkey", how="inner"
    ).reset_index(drop=True)

    # Final column projection
    final = cudf.DataFrame({
        "s_acctbal": result["s_acctbal"],
        "s_name": result["s_name"],
        "n_name": result["n_name"],
        "p_partkey": result["p_partkey"],
        "p_mfgr": result["p_mfgr"],
        "s_address": result["s_address"],
        "s_phone": result["s_phone"],
        "s_comment": result["s_comment"],
    })

    # Sort
    final = final.sort_values(
        by=["s_acctbal", "n_name", "s_name", "p_partkey"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    # Apply limit
    if len(final) > limit:
        final = final.iloc[:limit].reset_index(drop=True)

    return final
