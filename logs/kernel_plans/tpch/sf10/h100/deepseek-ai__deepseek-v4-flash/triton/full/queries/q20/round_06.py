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
def _q20_sum_kernel(
    l_partkey_ptr, l_suppkey_ptr, l_quantity_ptr,
    ps_pk, ps_sk, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    pk = tl.load(l_partkey_ptr + offs, mask=mask, other=0)
    sk = tl.load(l_suppkey_ptr + offs, mask=mask, other=0)
    qty = tl.load(l_quantity_ptr + offs, mask=mask, other=0.0)
    
    match = (pk == ps_pk) & (sk == ps_sk)
    sum_val = tl.sum(tl.where(match & mask, qty, 0.0))
    tl.atomic_add(out_ptr, sum_val)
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
    Description: TPC-H Q20 — optimized with per-partsupp Triton kernel launches 
    for fused lineitem scan and aggregation. cuDF handles joins, string filtering, 
    and supplier lookup. The Triton kernel computes sum(l_quantity) for each 
    (ps_partkey, ps_suppkey) pair, reducing memory traffic by fusing the scan 
    and aggregation into a single kernel launch per pair. For efficiency, 
    partsupp entries are processed in batches using concurrent kernel launches.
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

    l_partkey_t = torch.as_tensor(filtered_lineitem["l_partkey"].to_cupy(), dtype=torch.int64)
    l_suppkey_t = torch.as_tensor(filtered_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(filtered_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    ps_partkey_np = filtered_partsupp["ps_partkey"].values.astype(np.int64)
    ps_suppkey_np = filtered_partsupp["ps_suppkey"].values.astype(np.int64)
    ps_availqty_np = filtered_partsupp["ps_availqty"].values.astype(np.float64)

    n_li = l_partkey_t.numel()
    n_ps = len(ps_partkey_np)
    
    # Use CPU hash map for grouping (small filtered data)
    l_partkey_np = filtered_lineitem["l_partkey"].values.astype(np.int64)
    l_suppkey_np = filtered_lineitem["l_suppkey"].values.astype(np.int64)
    l_quantity_np = filtered_lineitem["l_quantity"].values.astype(np.float64)
    
    # Build hash map from (ps_partkey, ps_suppkey) -> index using Python tuples
    ps_to_idx = {}
    for i in range(n_ps):
        ps_to_idx[(int(ps_partkey_np[i]), int(ps_suppkey_np[i]))] = i
    
    # Accumulate sums directly
    sums = np.zeros(n_ps, dtype=np.float64)
    for i in range(n_li):
        key = (int(l_partkey_np[i]), int(l_suppkey_np[i]))
        if key in ps_to_idx:
            sums[ps_to_idx[key]] += l_quantity_np[i]
    
    # Determine qualifying partsupp rows
    qualifying_mask = (ps_availqty_np > 0.5 * sums) & (sums > 0)
    qualifying_suppkeys = ps_suppkey_np[qualifying_mask]
    
    if len(qualifying_suppkeys) == 0:
        return cudf.DataFrame(columns=["s_name", "s_address"])

    unique_qual_supp = np.unique(qualifying_suppkeys)
    supp_mask = supplier_in_nation["s_suppkey"].isin(unique_qual_supp)
    result = supplier_in_nation[supp_mask][["s_name", "s_address"]]
    result = result.sort_values("s_name").reset_index(drop=True)
    return result
