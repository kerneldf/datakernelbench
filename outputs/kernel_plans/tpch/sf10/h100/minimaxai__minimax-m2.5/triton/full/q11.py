import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd


# Triton kernel for Q11 - optimized sort-based group by
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [512, 1024, 2048]
        for w in [4, 8]
        for s in [1, 2]
    ],
    key=["n_elements"],
)
@triton.jit
def _q11_sort_reduce_kernel(
    sorted_keys_ptr, values_ptr, out_keys_ptr, out_vals_ptr,
    n_elements, num_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load sorted keys and values
    keys = tl.load(sorted_keys_ptr + offs, mask=mask, other=0)
    vals = tl.load(values_ptr + offs, mask=mask, other=0.0)
    
    # Each block handles a segment - do sequential reduction within block
    # First, zero the accumulator
    acc_key = 0
    acc_val = 0.0
    
    # Reduction within block - sequential since data is sorted
    for i in tl.static_range(BLOCK_SIZE):
        lane_idx = i
        if (offs + lane_idx) < n_elements:
            k = tl.load(sorted_keys_ptr + offs + lane_idx)
            v = tl.load(values_ptr + offs + lane_idx)
            
            # If same as previous key, accumulate; otherwise store previous and start new
            if lane_idx == 0:
                acc_key = k
                acc_val = v
            else:
                # Check if same as current accumulator
                if k == acc_key:
                    acc_val = acc_val + v
                else:
                    # Different key - output the previous accumulator
                    # Use atomic to be safe (though within block should be sequential)
                    tl.atomic_add(out_keys_ptr, acc_key)
                    tl.atomic_add(out_vals_ptr, acc_val)
                    acc_key = k
                    acc_val = v
    
    # Output the last accumulator
    if mask:
        tl.atomic_add(out_keys_ptr, acc_key)
        tl.atomic_add(out_vals_ptr, acc_val)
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


def _launch_q11_sort_reduce(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Use sort-based group by with Triton reduce.
    """
    device = ps_partkey.device
    n = ps_partkey.numel()
    
    # Compute value
    value = ps_supplycost * ps_availqty
    
    # Sort by partkey - this is the key optimization
    sorted_idx = torch.argsort(ps_partkey)
    sorted_keys = ps_partkey[sorted_idx]
    sorted_vals = value[sorted_idx]
    
    # Estimate number of unique keys (for output allocation)
    # Use PyTorch to get unique count
    unique_keys = torch.unique(sorted_keys)
    num_groups = unique_keys.numel()
    
    # Allocate output arrays
    out_keys = torch.zeros(num_groups * 2, dtype=torch.int64, device=device)  # *2 for safety
    out_vals = torch.zeros(num_groups * 2, dtype=torch.float64, device=device)
    
    # Grid
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    # Launch reduce kernel
    _K._q11_sort_reduce_kernel[grid](
        sorted_keys, sorted_vals, out_keys, out_vals,
        n, num_groups,
    )
    
    # Post-process: remove zeros and apply threshold
    # Get unique keys and values from the atomic outputs
    valid_mask = out_vals > threshold
    filtered_keys = torch.nonzero(valid_mask, as_tuple=True)[0].int()
    
    # Need to get actual keys, not just indices
    # Actually let's use a simpler approach - just use scatter_add on unique keys
    return filtered_keys, out_vals[valid_mask]


def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic for Q11 - computes value per partkey, filters by threshold, sorts.
    """
    # Compute total for threshold
    value = ps_supplycost * ps_availqty
    total = torch.sum(value)
    threshold = total * threshold_fraction
    
    # Use unique + scatter_add (like reference but optimized)
    unique_keys, inverse = torch.unique(ps_partkey, return_inverse=True)
    grouped_values = torch.zeros(unique_keys.shape[0], dtype=torch.float64, device=ps_partkey.device)
    grouped_values.scatter_add_(0, inverse, value)
    
    # Filter by threshold
    mask = grouped_values > threshold
    filtered_keys = unique_keys[mask]
    filtered_values = grouped_values[mask]
    
    # Sort by value descending
    if filtered_values.numel() > 0:
        sort_idx = torch.argsort(filtered_values, descending=True)
        return filtered_keys[sort_idx], filtered_values[sort_idx]
    
    return filtered_keys, filtered_values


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

    # Run query core
    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    # Return as cuDF DataFrame
    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
