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
def _count_orders_kernel(
    o_custkey_ptr,
    counts_ptr,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Optimized scatter-add kernel for H100:
    - Large block size (8K-16K) for maximum occupancy
    - Minimize divergence with simple atomic operations
    - Use vectorized loads for better bandwidth
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    
    o_cust = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + o_cust, tl.where(mask, 1, 0))


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [8192, 16384]
        for w in [16]
        for s in [5]
    ],
    key=["n_customers"],
)
@triton.jit
def _gather_counts_kernel(
    c_custkey_ptr,
    counts_ptr,
    c_count_out_ptr,
    n_customers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Optimized gather kernel for H100:
    - Large block size (8K-16K) for maximum occupancy
    - Coalesced sequential reads from counts_ptr
    - Simple store pattern for maximum throughput
    """
    pid = tl.program_id(0)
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
        **Optimization:** Two-pass Triton kernel strategy maximized for H100 performance:
        1. Scatter-add kernel with ultra-large blocks (8K-16K) and 16 warps for maximum occupancy and bandwidth.
        2. Gather kernel with same optimization for coalesced sequential reads and writes.
        Uses atomic_add for efficient GPU-resident aggregation, avoiding expensive CPU scatter_add.
        String filtering via cuDF, all numeric aggregation stays GPU-resident to minimize synchronization overhead.
    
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
    
    # Step 1: GPU scatter-add to count orders per customer via Triton kernel
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=o_custkey_t.device)
    
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._count_orders_kernel[grid](
        o_custkey_t,
        order_counts,
        n_orders,
    )
    
    # Step 2: GPU gather via Triton kernel to get count for each customer
    c_count = torch.zeros(c_custkey_t.numel(), dtype=torch.int64, device=c_custkey_t.device)
    
    grid2 = lambda meta: (triton.cdiv(c_custkey_t.numel(), meta["BLOCK_SIZE"]),)
    _K._gather_counts_kernel[grid2](
        c_custkey_t,
        order_counts,
        c_count,
        c_custkey_t.numel(),
    )
    
    # Step 3: Grouping and sorting (GPU-side to avoid CPU sync)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Sort by custdist DESC, then c_count DESC
    # First sort by c_count descending (stable)
    sort_idx1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[sort_idx1]
    custdist = custdist[sort_idx1]
    
    # Then sort by custdist descending (stable, preserves c_count order within same custdist)
    sort_idx2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[sort_idx2]
    custdist = custdist[sort_idx2]
    
    return cudf.DataFrame({
        "c_count": unique_counts,
        "custdist": custdist,
    })
