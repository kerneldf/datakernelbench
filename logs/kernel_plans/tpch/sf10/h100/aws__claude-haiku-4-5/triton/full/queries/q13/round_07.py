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
        for bs in [4096, 8192]
        for w in [16]
        for s in [5]
    ],
    key=["n_elements"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _count_and_gather_kernel(
    c_custkey_ptr,
    o_custkey_ptr,
    counts_ptr,
    c_count_out_ptr,
    n_customers,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: scatter-add for orders AND gather for customers in one pass.
    Reduces total memory bandwidth and kernel launch overhead.
    Uses block-level cooperation to process both datasets efficiently.
    """
    pid = tl.program_id(0)
    
    # Phase 1: scatter-add (all blocks cooperate on order counting)
    if pid < tl.cdiv(n_orders, BLOCK_SIZE):
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_orders
        o_cust = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
        tl.atomic_add(counts_ptr + o_cust, tl.where(mask, 1, 0))
    
    tl.debug_barrier()
    
    # Phase 2: gather (all blocks cooperate on customer count gathering)
    if pid < tl.cdiv(n_customers, BLOCK_SIZE):
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_customers
        c_cust = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
        count = tl.load(counts_ptr + c_cust, mask=mask, other=0)
        tl.store(c_count_out_ptr + offs, count, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [8, 16]
        for s in [4, 5]
    ],
    key=["n_elements"],
)
@triton.jit
def _unique_and_count_kernel(
    c_count_ptr,
    out_counts_ptr,
    out_vals_ptr,
    n_customers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Histogram kernel: count occurrences of each c_count value.
    Single pass over customer counts to build distribution.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    
    val = tl.load(c_count_ptr + offs, mask=mask, other=0)
    tl.atomic_add(out_counts_ptr + val, tl.where(mask, 1, 0))
    # Mark which values were seen
    tl.atomic_add(out_vals_ptr + val, tl.where(mask, 1, 0))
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
        **Optimization:** Fused single-kernel strategy combining scatter-add and gather in one GPU launch.
        Reduces kernel launch overhead and improves L2 cache reuse by processing both phases
        sequentially within the same kernel grid. Uses high occupancy (16 warps, 4K-8K blocks).
        String filtering via cuDF, all aggregation GPU-resident with atomic operations for efficiency.
    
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
    max_grid = max(triton.cdiv(n_orders, 4096), triton.cdiv(n_custs, 4096))
    
    # Single fused kernel: scatter-add orders, then gather for customers
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=o_custkey_t.device)
    c_count = torch.zeros(n_custs, dtype=torch.int64, device=c_custkey_t.device)
    
    # Launch with enough blocks to handle both phases
    grid = lambda meta: (max_grid,)
    _K._count_and_gather_kernel[grid](
        c_custkey_t,
        o_custkey_t,
        order_counts,
        c_count,
        n_custs,
        n_orders,
    )
    
    # Step 2: Histogram to get unique c_count values and their frequencies
    # Use sparse histogram approach
    max_count = c_count.max().item()
    count_hist = torch.zeros(max_count + 1, dtype=torch.int64, device=c_count.device)
    count_vals = torch.zeros(max_count + 1, dtype=torch.int64, device=c_count.device)
    
    grid_hist = lambda meta: (triton.cdiv(n_custs, meta["BLOCK_SIZE"]),)
    _K._unique_and_count_kernel[grid_hist](
        c_count,
        count_hist,
        count_vals,
        n_custs,
    )
    
    # Extract non-zero entries
    nonzero_mask = count_vals > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=True)[0]
    custdist = count_hist[unique_counts]
    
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
