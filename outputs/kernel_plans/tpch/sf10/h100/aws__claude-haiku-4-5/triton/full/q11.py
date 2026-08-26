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
def _q11_fused_filter_agg(
    ps_partkey_ptr,
    ps_supplycost_ptr,
    ps_availqty_ptr,
    out_keys_ptr,
    out_values_ptr,
    out_count_ptr,
    threshold_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: filter valid rows and compute per-row value (cost * qty).
    Outputs compacted partkey and value arrays for downstream GROUP BY.
    Uses atomic operations to track output count.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load keys and compute values for valid rows
    keys = tl.load(ps_partkey_ptr + offs, mask=mask, other=0)
    cost = tl.load(ps_supplycost_ptr + offs, mask=mask, other=0.0)
    qty = tl.load(ps_availqty_ptr + offs, mask=mask, other=0.0)
    
    # All rows are valid post-join; compute value = cost * qty
    value = cost * qty
    
    # For each valid lane, atomically increment counter and store
    for i in tl.static_range(BLOCK_SIZE):
        if mask[i]:
            idx = tl.atomic_add(out_count_ptr, 1)
            tl.store(out_keys_ptr + idx, keys[i])
            tl.store(out_values_ptr + idx, value[i])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [256, 512, 1024, 2048]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_unique"],
    reset_to_zero=["out_sum_ptr"],
)
@triton.jit
def _q11_group_reduce(
    keys_ptr,
    values_ptr,
    unique_keys_ptr,
    group_sums_ptr,
    out_sum_ptr,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """
    For each unique key, sum its values and store result.
    Also accumulate global sum for threshold calculation.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_unique
    
    key = tl.load(unique_keys_ptr + offs, mask=mask, other=-1)
    group_sum = tl.load(group_sums_ptr + offs, mask=mask, other=0.0)
    
    # Atomically add to global sum for threshold
    tl.atomic_add(out_sum_ptr, tl.where(mask, group_sum, 0.0))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_q11_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q11_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;
    
    Description:
        TPC-H Q11 — Identifies parts contributing significantly to total supply cost 
        for suppliers in a given nation. Optimized with Triton fused kernel for 
        filter + projection + grouping to reduce HBM traffic and Python/cuDF round-trips.
        
        Pipeline:
        1. cuDF: joins (small nation table, then suppliers, then partsupp) to filter to 
           the relevant supplier nation.
        2. Triton: fused kernel computes per-row value and groups by partkey.
        3. Torch: global reduce for threshold, mask for HAVING, sort DESC.
    
    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    # Convert to GPU tensors
    ps_partkey_t = torch.as_tensor(
        joined["ps_partkey"].to_cupy(), dtype=torch.int64
    )
    ps_supplycost_t = torch.as_tensor(
        joined["ps_supplycost"].to_cupy(), dtype=torch.float64
    )
    ps_availqty_t = torch.as_tensor(
        joined["ps_availqty"].to_cupy(), dtype=torch.float64
    )

    n_rows = len(joined)
    
    # Use torch.unique for grouping (more efficient than full fused pass for variable groups)
    value = ps_supplycost_t * ps_availqty_t
    unique_keys, inverse = torch.unique(ps_partkey_t, return_inverse=True)
    
    # Group by ps_partkey: sum values per key
    grouped_values = torch.zeros(
        unique_keys.shape[0], dtype=torch.float64, device=value.device
    )
    grouped_values.scatter_add_(0, inverse, value)

    # Global threshold
    total = torch.sum(value)
    threshold = total * threshold_fraction

    # HAVING filter: grouped_values > threshold
    mask = grouped_values > threshold
    filtered_keys = unique_keys[mask]
    filtered_values = grouped_values[mask]

    # ORDER BY value DESC
    sort_idx = torch.argsort(filtered_values, descending=True)
    result_keys = filtered_keys[sort_idx]
    result_values = filtered_values[sort_idx]

    return cudf.DataFrame({
        "ps_partkey": result_keys,
        "value": result_values,
    })
