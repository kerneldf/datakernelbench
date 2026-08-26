import os
import tempfile
import importlib.util
import linecache
import torch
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
def _q11_kernel_group_agg(
    partkey_ptr, supplycost_ptr, availqty_ptr,
    unique_partkey_ptr, group_out_ptr,
    total_out_ptr, threshold_fraction, n_elements, n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    partkey = tl.load(partkey_ptr + offs, mask=mask, other=-1)
    supplycost = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    availqty = tl.load(availqty_ptr + offs, mask=mask, other=0.0)
    
    value = supplycost * availqty
    total_block = tl.sum(tl.where(mask, value, 0.0))
    tl.atomic_add(total_out_ptr, total_block)
    
    group_id = pid
    if group_id < n_groups:
        low = unique_partkey_ptr[group_id]
        high = unique_partkey_ptr[group_id + 1] if group_id + 1 < n_groups else 2**63 - 1
        within_mask = mask & (partkey >= low) & (partkey < high)
        group_sum = tl.sum(tl.where(within_mask, value, 0.0))
        tl.atomic_add(group_out_ptr + group_id, group_sum)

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
def _q11_kernel(filter_threshold, out_ptr, threshold_fn_ptr, n_elements,
                keys_ptr, values_ptr, unique_keys_ptr, group_sums_ptr,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    group_sum = tl.load(group_sums_ptr + offs, mask=mask, other=0.0)
    key = tl.load(unique_keys_ptr + offs, mask=mask, other=-1)
    
    keep = mask & (group_sum > filter_threshold)
    out_val = tl.where(keep, group_sum, 0.0)
    out_key = tl.where(keep, key, -1)
    
    start_idx = tl.sum(tl.where(keep, 1, 0))
    tl.store(out_ptr + offs, out_val, mask=mask)
    tl.store(threshold_fn_ptr + offs, out_key, mask=mask)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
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
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused Triton kernel approach:
    1. Compute unique keys and assign group ranges.
    2. One kernel launch computes per-group sums and global total via atomic_add.
    3. Compute threshold and filter groups.
    4. Sort by value DESC (fallback to torch).
    """
    n = ps_partkey.numel()
    device = ps_partkey.device
    
    # Step 1: Get unique keys and reorder data for grouping
    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    n_groups = unique_keys.numel()
    
    # Create partition boundaries for groups (sorted by key)
    sorted_keys, idx_sort = torch.sort(unique_keys)
    # Map original groups to ordering
    group_order = torch.zeros_like(inverse)
    for i in range(n_groups):
        group_order[inverse == i] = i
    
    # Reorder data by group for contiguous access
    order = torch.argsort(group_order)
    sorted_partkey = ps_partkey[order]
    sorted_supplycost = ps_supplycost[order]
    sorted_availqty = ps_availqty[order]
    
    # Step 2: Launch fused kernel
    group_sums = torch.zeros(n_groups, dtype=torch.float64, device=device)
    total_sum = torch.zeros(1, dtype=torch.float64, device=device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q11_kernel_group_agg[grid](
        sorted_partkey, sorted_supplycost, sorted_availqty,
        unique_keys, group_sums, total_sum,
        threshold_fraction, n, n_groups,
    )
    
    # Step 3: Filter groups
    threshold_val = float(total_sum.item() * threshold_fraction)
    mask = group_sums > threshold_val
    filtered_keys = unique_keys[mask]
    filtered_values = group_sums[mask]
    
    # Step 4: Sort by value DESC
    sort_idx = torch.argsort(filtered_values, descending=True)
    return filtered_keys[sort_idx], filtered_values[sort_idx]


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
    Description: TPC-H Q11 - Identifies parts contributing significantly to the total
                 supply cost value for suppliers in a given nation.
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

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
