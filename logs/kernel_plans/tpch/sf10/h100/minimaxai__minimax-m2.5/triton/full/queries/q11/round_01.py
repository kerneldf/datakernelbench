import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd


# Triton kernels for Q11 - fused compute + group-by aggregate
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# Kernel 1: Compute value and accumulate per ps_partkey using atomic_add
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [1, 2]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q11_compute_aggregate_kernel(
    partkey_ptr, supplycost_ptr, availqty_ptr,
    out_ptr, n_elements, max_partkey,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load data - use max_partkey as safe fallback for out-of-bounds
    partkey = tl.load(partkey_ptr + offs, mask=mask, other=max_partkey)
    supplycost = tl.load(supplycost_ptr + offs, mask=mask, other=0.0)
    availqty = tl.load(availqty_ptr + offs, mask=mask, other=0.0)
    
    # Compute value = supplycost * availqty
    value = supplycost * availqty
    
    # Accumulate into output using atomic_add
    # Each unique partkey gets its sum accumulated
    for i in range(BLOCK_SIZE):
        if mask and i < BLOCK_SIZE:
            pk = partkey[i]
            val = value[i]
            # Only accumulate valid partkeys (within expected range)
            if pk > 0 and pk <= max_partkey:
                tl.atomic_add(out_ptr + pk, val)

# Kernel 2: Count valid groups (for allocating result)
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [1]
    ],
    key=["n_elements"],
)
@triton.jit
def _q11_count_groups_kernel(
    agg_ptr, valid_counts_ptr, threshold, n_elements, max_partkey,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load aggregated value
    val = tl.load(agg_ptr + offs, mask=mask, other=0.0)
    
    # Check if above threshold - use count array
    keep = (val > threshold) & (offs <= max_partkey)
    
    # Count valid groups using atomic_add
    for i in range(BLOCK_SIZE):
        if keep and i < BLOCK_SIZE:
            tl.atomic_add(valid_counts_ptr, 1)
'''


def _load_kernels():
    """Load Triton kernels from the source string into a module."""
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


def _launch_q11_aggregate(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold: float,
    total_sum: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Launch fused Triton kernel for Q11:
    1. Compute value = supplycost * availqty per row
    2. Group by ps_partkey using atomic_add
    3. Return filtered and sorted results
    
    Returns (filtered_keys, filtered_values) sorted by value DESC.
    """
    device = ps_partkey.device
    n = ps_partkey.numel()
    
    # Determine max partkey for array allocation
    max_partkey = int(ps_partkey.max().item())
    
    # Allocate aggregation array (size = max_partkey + 1, index by partkey)
    # Using float64 for precision
    agg_array = torch.zeros(max_partkey + 1, dtype=torch.float64, device=device)
    
    # Grid: enough blocks to cover all elements
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    # Launch compute + aggregate kernel
    _K._q11_compute_aggregate_kernel[grid](
        ps_partkey, ps_supplycost, ps_availqty,
        agg_array, n, max_partkey,
    )
    
    # Now filter by threshold
    # threshold = total_sum * threshold_fraction
    thresh_tensor = torch.tensor([threshold], dtype=torch.float64, device=device)
    
    # Get indices where value > threshold
    # Use PyTorch for the filtering/sorting part (more efficient for this size)
    valid_mask = agg_array > threshold
    filtered_keys = torch.nonzero(valid_mask, as_tuple=True)[0].to(torch.int64)
    filtered_values = agg_array[valid_mask]
    
    # Sort by value descending
    if filtered_values.numel() > 0:
        sort_idx = torch.argsort(filtered_values, descending=True)
        filtered_keys = filtered_keys[sort_idx]
        filtered_values = filtered_values[sort_idx]
    
    return filtered_keys, filtered_values


def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic for Q11 - computes value per partkey, filters by threshold, sorts.
    
    This replaces the reference's PyTorch unique+scatter_add with a fused Triton kernel
    that performs compute+aggregate in a single pass using atomic_add.
    """
    # Compute total for threshold
    value = ps_supplycost * ps_availqty
    total = torch.sum(value)
    threshold = total * threshold_fraction
    
    # Launch Triton kernel for aggregate + filter + sort
    return _launch_q11_aggregate(
        ps_partkey, ps_supplycost, ps_availqty,
        threshold.item(), total.item()
    )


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
                 
                 Optimizations applied:
                 - cuDF: join operations (nation filter, supplier-nation join, partsupp join)
                 - Triton: fused compute + group-by aggregate using atomic_add
                   (single kernel launch instead of PyTorch unique+scatter_add)
                   - Computes value = supplycost * availqty per row
                   - Accumulates into per-partkey sums using atomic operations
                   - Filter and sort done in PyTorch (efficient for result set size)
    
    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation - cuDF handles strings efficiently
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    # Convert to tensors - use float64 for financial calculations
    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    # Run optimized query core with Triton
    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    # Return as cuDF DataFrame
    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
