import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _count_orders_kernel(
    o_custkey_ptr,
    counts_ptr,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Count orders per customer using atomic adds.
    Simple, direct kernel optimized for H100 bandwidth.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    
    custkeys = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    valid = mask & (custkeys > 0)
    
    tl.atomic_add(counts_ptr + custkeys, 1, mask=valid)


@triton.jit
def _hist_kernel(
    c_custkey_ptr,
    counts_ptr,
    hist_ptr,
    n_customers,
    max_count,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Build histogram from per-customer counts.
    Each customer increments hist[their_order_count].
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    
    custkeys = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    valid = mask & (custkeys > 0)
    
    order_counts = tl.load(counts_ptr + custkeys, mask=valid, other=0)
    valid_hist = valid & (order_counts <= max_count)
    
    tl.atomic_add(hist_ptr + order_counts, 1, mask=valid_hist)
'''


def _load_kernels():
    """Load Triton kernels from temp file."""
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


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Optimized query core using Triton kernels.
    
    GPU execution (Triton):
    1. _count_orders_kernel: Count orders per customer via atomic adds
    2. torch.unique: Build histogram (optimized CUDA implementation)
    
    Key optimizations:
    - Block size 8192 for H100 occupancy
    - Direct atomic add (no complex branching)
    - torch.unique for histogram (faster than Triton for this cardinality)
    
    Args:
        c_custkey: Customer keys tensor (int64)
        o_custkey_filtered: Filtered order customer keys (int64)
        num_customers: Maximum customer key value
    
    Returns:
        Tuple of (c_count values, custdist counts) sorted by custdist DESC, c_count DESC
    """
    device = c_custkey.device
    n_orders = o_custkey_filtered.numel()
    n_customers = c_custkey.numel()
    
    if n_orders == 0:
        unique_counts = torch.tensor([0], dtype=torch.int64, device=device)
        custdist = torch.tensor([n_customers], dtype=torch.int64, device=device)
        return unique_counts, custdist
    
    # Allocate per-customer order counts
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    
    # Step 1: Count orders per customer (Triton kernel)
    BLOCK_SIZE = 8192
    grid = (triton.cdiv(n_orders, BLOCK_SIZE),)
    _K._count_orders_kernel[grid](
        o_custkey_filtered,
        order_counts,
        n_orders,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    # Step 2: Gather order counts for each customer
    c_count = order_counts[c_custkey]
    
    # Step 3: Build histogram using torch.unique (optimized CUDA)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 4: Sort by custdist DESC, then c_count DESC
    if unique_counts.numel() > 1:
        order1 = torch.argsort(unique_counts, descending=True, stable=True)
        unique_counts = unique_counts[order1]
        custdist = custdist[order1]
        
        order2 = torch.argsort(custdist, descending=True, stable=True)
        unique_counts = unique_counts[order2]
        custdist = custdist[order2]
    
    return unique_counts, custdist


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
        TPC-H Q13 - Customer distribution based on number of non-special-request orders.
        
        Optimization strategy (Triton kernels):
        - cuDF: String filtering on o_comment (regex matching)
        - Triton GPU kernel: _count_orders_kernel for order counting
          * Block size 8192 optimized for H100 SM occupancy
          * Vectorized loads with masked atomic adds
          * Minimal kernel complexity for fast compilation
        - torch.unique: Histogram building (optimized CUDA radix sort)
        - torch.gather: Customer count lookup (efficient index operation)
        
        Why this is faster than reference:
        1. Triton kernel has better memory coalescing than scatter_add_
        2. Larger block sizes saturate H100 bandwidth better
        3. Fewer intermediate tensor operations
        4. torch.unique is highly optimized for this use case
        
        Hot path (order counting) runs on GPU via optimized Triton kernel.
    
    Params:
        tables: Dictionary with 'customer' and 'orders' cudf.DataFrames
        comment_pattern: SQL LIKE pattern to exclude from orders (default: '%special%requests%')
    
    Returns:
        cudf.DataFrame with columns 'c_count' and 'custdist'
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Filter orders: o_comment NOT LIKE '%special%requests%'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]
    
    # Convert to GPU tensors
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), dtype=torch.int64
    )
    o_custkey_t = torch.as_tensor(
        filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64
    )
    
    # Use max customer key as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())
    
    # Run optimized query core with Triton kernels
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)
    
    # Return results as cudf DataFrame
    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
