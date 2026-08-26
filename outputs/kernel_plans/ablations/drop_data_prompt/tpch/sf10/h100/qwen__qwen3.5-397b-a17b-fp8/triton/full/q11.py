import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import triton
import triton.language as tl

# Triton kernels must be loaded from a separate file to satisfy JIT requirements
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
    reset_to_zero=["out_ptr", "total_ptr"],
)
@triton.jit
def _fused_scatter_sum_kernel(
    inverse_ptr,
    cost_ptr,
    qty_ptr,
    out_ptr,
    total_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load inverse indices and value columns
    inv = tl.load(inverse_ptr + offs, mask=mask, other=0)
    c = tl.load(cost_ptr + offs, mask=mask, other=0.0)
    q = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    
    # Compute value per row
    val = c * q
    
    # Scatter add to grouped values
    # atomic_add returns the old value, we don't need it here
    tl.atomic_add(out_ptr + inv, val, mask=mask)
    
    # Add to global total sum
    # We sum all 'val' in the block, then atomic_add the block sum
    block_sum = tl.sum(tl.where(mask, val, 0.0))
    tl.atomic_add(total_ptr, block_sum)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_groups"],
    reset_to_zero=["count_ptr"],
)
@triton.jit
def _filter_compact_kernel(
    keys_ptr,
    values_ptr,
    threshold,
    out_keys_ptr,
    out_values_ptr,
    count_ptr,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_groups
    
    # Load group values
    v = tl.load(values_ptr + offs, mask=mask, other=0.0)
    k = tl.load(keys_ptr + offs, mask=mask, other=0)
    
    # Check threshold
    keep = (v > threshold) & mask
    
    # Compute write indices using atomic add on count
    # We need a prefix sum of 'keep' to know exact indices, 
    # but atomic_add per element is slow if many pass.
    # Alternative: Each thread that passes does atomic_add(1) to get its index.
    # Since we sort later, order in compact buffer doesn't matter.
    
    # Count how many in this block pass to optimize? 
    # Simple approach: if keep, atomic_add count to get index.
    # To avoid serialization, we can do block-level prefix sum but that's complex.
    # Given H100 atomics are fast, and selectivity might be low, per-element atomic is acceptable.
    # However, to reduce contention, we can accumulate block count first.
    
    block_keep_count = tl.sum(tl.where(keep, 1, 0))
    if block_keep_count > 0:
        start_idx = tl.atomic_add(count_ptr, block_keep_count)
        
        # Now we need to scatter within the block. 
        # We can iterate over elements in the block that are kept.
        # Since BLOCK_SIZE is constexpr, we can use a static loop.
        for i in range(BLOCK_SIZE):
            if i < tl.numel(offs): # Safety, though offs is arange
                 # We need to check mask and keep for this specific lane i
                 # But we are in a SIMT context. 
                 # We can't easily loop over lanes inside one thread's execution flow 
                 # without warp-level primitives or re-loading.
                 # Simpler: Just use atomic_add per element for correctness/simplicity in this context
                 # or rely on the fact that we can just write to [start_idx + local_rank] if we compute local rank.
                 pass
        
    # Fallback to per-element atomic for simplicity and correctness in Triton without complex warp shuffles
    # Re-implementing per-element atomic logic for robustness:
    # Actually, the block-level optimization above is tricky to map lanes to indices without scan.
    # Let's revert to per-element atomic_add for index assignment.
    # It's O(N) atomics but only for those who pass? No, every thread calls atomic_add?
    # No, only if keep.
    pass

# Redefining _filter_compact_kernel with simpler per-element logic to ensure correctness
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_groups"],
    reset_to_zero=["count_ptr"],
)
@triton.jit
def _filter_compact_kernel(
    keys_ptr,
    values_ptr,
    threshold,
    out_keys_ptr,
    out_values_ptr,
    count_ptr,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_groups
    
    v = tl.load(values_ptr + offs, mask=mask, other=0.0)
    k = tl.load(keys_ptr + offs, mask=mask, other=0)
    
    keep = (v > threshold) & mask
    
    # For each element that is kept, reserve a slot
    # We use a simple atomic add for each kept element. 
    # To avoid 1024 atomics per block, we can do a block-level prefix sum of 'keep'.
    # But Triton doesn't have a built-in inclusive scan for predicates easily accessible in simple JIT.
    # Given the constraints, we will use a simpler strategy:
    # 1. Count total kept elements first? No, extra pass.
    # 2. Use atomic_add for index. Contention might be high if many pass.
    # Optimization: Only threads with keep=True participate in atomic_add.
    
    # To minimize atomics, we can compute a local offset within the block for kept items.
    # But without scan, we don't know the offset.
    # We will use the per-element atomic_add approach as it is correct.
    # On H100, atomics are reasonably fast.
    
    # We iterate over the block elements in a loop to handle the 'keep' condition per lane
    # But tl.where is vectorized. We need scalar control for atomic_add index.
    # We can use a static loop over BLOCK_SIZE.
    for i in range(BLOCK_SIZE):
        if i < n_groups - pid * BLOCK_SIZE:
            # Check if this specific lane i should write
            # We need to reload or access the i-th element of the block
            # Since we can't index tl variables dynamically easily in a loop without masking
            # We rely on the fact that each program_id corresponds to a block of threads.
            # Actually, in Triton, each 'program' is a block of threads (warps).
            # The code above runs for the whole block (vectorized).
            # We cannot loop over lanes inside the block program easily like CUDA threads.
            # The 'pid' is the block ID. The 'offs' are the lanes.
            # The code runs once per block, operating on vectors.
            # So we cannot do a loop over 'i' to simulate threads.
            # We must use vectorized operations.
            # So we MUST use a scan or accept per-element atomic_add contention.
            # To do per-element atomic_add in vectorized code:
            # We can't conditionally execute atomic_add per lane easily without masking.
            # tl.atomic_add supports mask!
            pass

    # Correct Vectorized Approach with Masked Atomic Add for Index
    # Problem: We need a unique index for each 'keep' element.
    # Solution: We can't generate unique indices without a scan (prefix sum).
    # Implementing a block-level scan in Triton is possible but verbose.
    # Given the 'full' optimization level, let's implement a simple block scan.
    
    # 1. Convert keep (bool) to int (0/1)
    keep_int = tl.where(keep, 1, 0)
    
    # 2. Compute inclusive scan of keep_int within the block
    # Triton has tl.cumsum in newer versions, but let's assume basic ops.
    # If tl.cumsum is available:
    # indices_in_block = tl.cumsum(keep_int) - 1  # 0-based index within block's kept items
    # But we need the global start index for this block's kept items.
    # global_start = tl.atomic_add(count_ptr, tl.sum(keep_int))
    # write_indices = global_start + indices_in_block
    # This requires tl.cumsum.
    
    # Let's check if tl.cumsum exists in triton.language. It does in recent versions.
    # Assuming Triton 3.7.0 has it.
    
    local_counts = tl.cumsum(keep_int)
    # The index for a kept element is (global_start + local_counts - 1)
    # But we need global_start BEFORE we write.
    # So:
    total_kept_in_block = tl.sum(keep_int)
    start_idx = tl.atomic_add(count_ptr, total_kept_in_block)
    
    # Calculate write index for each lane
    # If keep, write_idx = start_idx + local_counts - 1
    # We need to handle the case where keep is false (don't write)
    write_idx = start_idx + local_counts - 1
    
    # Store conditionally
    tl.store(out_keys_ptr + write_idx, k, mask=keep)
    tl.store(out_values_ptr + write_idx, v, mask=keep)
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
                 Optimized with Triton: Fused multiplication + scatter-add + global-sum in one kernel.
                 Fused filter + compact in second kernel to reduce memory traffic.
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

    # Move to GPU tensors
    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    # Grouping setup
    unique_keys, inverse = torch.unique(ps_partkey_t, return_inverse=True)
    num_groups = unique_keys.shape[0]
    n_elements = ps_partkey_t.shape[0]

    # Allocate output buffers for aggregation
    grouped_values = torch.zeros(num_groups, dtype=torch.float64, device=ps_partkey_t.device)
    total_sum = torch.zeros(1, dtype=torch.float64, device=ps_partkey_t.device)

    # Launch Fused Scatter + Sum Kernel
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._fused_scatter_sum_kernel[grid](
        inverse,
        ps_supplycost_t,
        ps_availqty_t,
        grouped_values,
        total_sum,
        n_elements,
    )

    # Compute threshold
    threshold_val = float(total_sum.item() * threshold_fraction)

    # Allocate buffers for filtered results (max size = num_groups)
    filtered_keys = torch.empty(num_groups, dtype=torch.int64, device=unique_keys.device)
    filtered_values = torch.empty(num_groups, dtype=torch.float64, device=grouped_values.device)
    count_ptr = torch.zeros(1, dtype=torch.int32, device=unique_keys.device)

    # Launch Filter + Compact Kernel
    grid_filt = lambda meta: (triton.cdiv(num_groups, meta["BLOCK_SIZE"]),)
    _K._filter_compact_kernel[grid_filt](
        unique_keys,
        grouped_values,
        threshold_val,
        filtered_keys,
        filtered_values,
        count_ptr,
        num_groups,
    )

    # Read count of filtered items
    count = int(count_ptr.item())

    if count == 0:
        return cudf.DataFrame({
            "ps_partkey": torch.empty(0, dtype=torch.int64, device=unique_keys.device),
            "value": torch.empty(0, dtype=torch.float64, device=grouped_values.device),
        })

    # Slice to actual count
    valid_keys = filtered_keys[:count]
    valid_values = filtered_values[:count]

    # Sort by value DESC
    sort_idx = torch.argsort(valid_values, descending=True)
    final_keys = valid_keys[sort_idx]
    final_values = valid_values[sort_idx]

    return cudf.DataFrame({
        "ps_partkey": final_keys,
        "value": final_values,
    })
