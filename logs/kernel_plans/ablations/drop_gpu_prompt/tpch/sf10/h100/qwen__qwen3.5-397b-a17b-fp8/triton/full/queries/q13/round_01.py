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

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_orders"],
    reset_to_zero=["customer_order_counts_ptr"],
)
@triton.jit
def _count_orders_per_customer_kernel(
    o_custkey_ptr,
    customer_order_counts_ptr,
    n_orders,
    max_custkey,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Triton kernel: Count orders per customer using atomic operations.
    Each order increments the count for its customer.
    Memory-bound: one pass through orders, atomic adds to customer counts.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    
    # Load customer keys for this block of orders
    custkeys = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    
    # Validate customer keys are in valid range
    valid_mask = mask & (custkeys > 0) & (custkeys <= max_custkey)
    
    # Atomic increment for each valid order
    # Use tl.static_range for scalar loop to handle atomics properly
    for i in tl.static_range(BLOCK_SIZE):
        if i < n_orders:
            idx = pid * BLOCK_SIZE + i
            if idx < n_orders:
                custkey = tl.load(o_custkey_ptr + idx)
                if custkey > 0 and custkey <= max_custkey:
                    tl.atomic_add(customer_order_counts_ptr + custkey, 1)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_customers"],
    reset_to_zero=["count_histogram_ptr"],
)
@triton.jit
def _build_count_histogram_kernel(
    c_custkey_ptr,
    customer_order_counts_ptr,
    count_histogram_ptr,
    n_customers,
    max_count,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Triton kernel: Build histogram of order counts.
    For each customer, read their order count and increment histogram[count].
    Memory-bound: one pass through customers, atomic adds to histogram.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    
    # Load customer keys
    custkeys = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    
    # For each customer, get their order count and increment histogram
    for i in tl.static_range(BLOCK_SIZE):
        if i < n_customers:
            idx = pid * BLOCK_SIZE + i
            if idx < n_customers:
                custkey = tl.load(c_custkey_ptr + idx)
                if custkey > 0:
                    order_count = tl.load(customer_order_counts_ptr + custkey)
                    if order_count <= max_count:
                        tl.atomic_add(count_histogram_ptr + order_count, 1)
'''


def _load_kernels():
    """Load Triton kernels from temp file (required for @triton.jit)."""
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


def _launch_count_orders(
    o_custkey: torch.Tensor,
    customer_order_counts: torch.Tensor,
    max_custkey: int,
) -> None:
    """Launch kernel to count orders per customer."""
    n_orders = o_custkey.numel()
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._count_orders_per_customer_kernel[grid](
        o_custkey,
        customer_order_counts,
        n_orders,
        max_custkey,
    )


def _launch_build_histogram(
    c_custkey: torch.Tensor,
    customer_order_counts: torch.Tensor,
    count_histogram: torch.Tensor,
    max_count: int,
) -> None:
    """Launch kernel to build histogram of order counts."""
    n_customers = c_custkey.numel()
    grid = lambda meta: (triton.cdiv(n_customers, meta["BLOCK_SIZE"]),)
    _K._build_count_histogram_kernel[grid](
        c_custkey,
        customer_order_counts,
        count_histogram,
        n_customers,
        max_count,
    )


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Optimized query core using Triton kernels.
    
    GPU execution (Triton):
    1. _count_orders_per_customer_kernel: Count orders per customer (atomic adds)
    2. _build_count_histogram_kernel: Build histogram of counts (atomic adds)
    
    This fuses the scatter_add and histogram operations into GPU kernels,
    reducing HBM traffic and kernel launch overhead vs. multiple torch operations.
    
    Args:
        c_custkey: Customer keys tensor (int64)
        o_custkey_filtered: Filtered order customer keys (int64)
        num_customers: Maximum customer key value
    
    Returns:
        Tuple of (c_count values, custdist counts) sorted by custdist DESC, c_count DESC
    """
    device = c_custkey.device
    
    # Allocate customer order counts array (indexed by customer key)
    # Size is max_custkey + 1 to use customer keys as direct indices
    customer_order_counts = torch.zeros(
        num_customers + 1, dtype=torch.int64, device=device
    )
    
    # Step 1: Count orders per customer using Triton kernel
    _launch_count_orders(o_custkey_filtered, customer_order_counts, num_customers)
    
    # Step 2: Gather order counts for each customer
    # This is a simple index operation (LEFT OUTER JOIN semantics)
    c_count = customer_order_counts[c_custkey]
    
    # Step 3: Build histogram of counts using Triton kernel
    # Estimate max count (orders per customer is typically small)
    max_count = int(c_count.max().item()) if c_count.numel() > 0 else 0
    max_count = max(max_count, 1)  # Ensure at least 1 for histogram size
    
    count_histogram = torch.zeros(
        max_count + 1, dtype=torch.int64, device=device
    )
    
    _launch_build_histogram(c_custkey, customer_order_counts, count_histogram, max_count)
    
    # Step 4: Extract non-zero histogram entries (c_count, custdist pairs)
    # Find indices where histogram > 0
    nonzero_mask = count_histogram > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=True)[0]
    custdist = count_histogram[unique_counts]
    
    # Step 5: Sort by custdist DESC, then c_count DESC
    # Use stable sort: first by c_count DESC, then by custdist DESC
    if unique_counts.numel() > 0:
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
        
        Optimization strategy (Triton fused kernels):
        - cuDF: String filtering on o_comment (necessary - strings handled efficiently in cuDF)
        - Triton GPU kernels: 
          * _count_orders_per_customer_kernel: Fused order counting with atomic adds
          * _build_count_histogram_kernel: Fused histogram building with atomic adds
        - Benefits: Reduced HBM traffic via fusion, fewer kernel launches, 
          compiled GPU code for memory-bound scan operations
        
        The hot path (order counting and histogram building) runs entirely on GPU
        via Triton kernels, avoiding multiple torch eager operations and reducing
        memory bandwidth pressure through kernel fusion.
    
    Params:
        tables: Dictionary with 'customer' and 'orders' cudf.DataFrames
        comment_pattern: SQL LIKE pattern to exclude from orders (default: '%special%requests%')
    
    Returns:
        cudf.DataFrame with columns 'c_count' and 'custdist'
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # cuDF handles string operations efficiently; convert SQL LIKE to regex
    # '%special%requests%' -> '.*special.*requests.*' (contains 'special' then 'requests')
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
