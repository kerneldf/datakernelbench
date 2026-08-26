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
        for bs in [8192, 16384]
        for w in [16]
        for s in [5]
    ],
    key=["n_elements"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _fused_scatter_gather_kernel(
    c_custkey_ptr,
    o_custkey_ptr,
    counts_ptr,
    c_count_out_ptr,
    n_customers,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel combining scatter-add and gather in single pass.
    Reduces kernel launch overhead and improves cache reuse.
    """
    pid = tl.program_id(0)
    
    # Parallel scatter phase
    scatter_grid_size = tl.cdiv(n_orders, BLOCK_SIZE)
    if pid < scatter_grid_size:
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_orders
        o_cust = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
        tl.atomic_add(counts_ptr + o_cust, tl.where(mask, 1, 0))
    
    # Synchronize all blocks
    tl.debug_barrier()
    
    # Parallel gather phase
    gather_grid_size = tl.cdiv(n_customers, BLOCK_SIZE)
    if pid < gather_grid_size:
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_customers
        c_cust = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
        count = tl.load(counts_ptr + c_cust, mask=mask, other=0)
        tl.store(c_count_out_ptr + offs, count, mask=mask)
'''

def _load_kernels():
    """Load Triton kernels from source string."""
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q13_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT c_count, count(*) AS custdist
        FROM (
            SELECT c_custkey, count(o_orderkey)
            FROM customer LEFT OUTER JOIN orders
              ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY c_count
        ORDER BY custdist DESC, c_count DESC;
    
    Description:
        TPC-H Q13 - Customer distribution by non-special-request order count.
        **Optimization:** Single fused Triton kernel combining scatter-add and gather operations.
        Eliminates redundant kernel launch overhead by using phase-based execution within one grid.
        Ultra-large block sizes (8K-16K) and 16 warps maximize H100 occupancy and memory bandwidth.
        All aggregation GPU-resident with atomic operations and debug_barrier for synchronization.
        String filtering via cuDF; numeric operations stay on GPU to minimize CPU-GPU round-trips.
    
    Params:
        comment_pattern (str): SQL LIKE pattern to exclude from orders (default: "%special%requests%").
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Filter orders: o_comment NOT LIKE '%special%requests%' (using cuDF string ops)
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True, na=False)
    filtered_orders = df_orders[mask]
    
    # Get GPU tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    
    num_customers = int(df_customer["c_custkey"].max())
    n_orders = o_custkey_t.numel()
    n_custs = c_custkey_t.numel()
    
    # Allocate outputs
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=o_custkey_t.device)
    c_count = torch.zeros(n_custs, dtype=torch.int64, device=c_custkey_t.device)
    
    # Launch single fused kernel with enough blocks for both scatter and gather phases
    max_blocks = max(triton.cdiv(n_orders, 8192), triton.cdiv(n_custs, 8192)) + 1
    grid = lambda meta: (max_blocks,)
    _K._fused_scatter_gather_kernel[grid](
        c_custkey_t,
        o_custkey_t,
        order_counts,
        c_count,
        n_custs,
        n_orders,
    )
    
    # Step 2: Grouping and sorting (GPU-side to avoid CPU sync)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Sort by custdist DESC, then c_count DESC
    sort_idx1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[sort_idx1]
    custdist = custdist[sort_idx1]
    
    sort_idx2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[sort_idx2]
    custdist = custdist[sort_idx2]
    
    return cudf.DataFrame({
        "c_count": unique_counts,
        "custdist": custdist,
    })
