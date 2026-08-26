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
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [1, 2]
    ],
    key=["n_orders"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _count_orders_kernel(
    o_custkey_ptr,
    counts_ptr,
    n_orders,
    max_custkey,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Count orders per customer using atomic adds.
    Each order increments the count for its customer key.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    
    custkeys = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    valid = (custkeys > 0) & (custkeys <= max_custkey) & mask
    
    for i in tl.static_range(BLOCK_SIZE):
        idx = pid * BLOCK_SIZE + i
        key = tl.load(o_custkey_ptr + idx, mask=idx < n_orders, other=0)
        if key > 0 and key <= max_custkey:
            tl.atomic_add(counts_ptr + key, 1)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [1, 2]
    ],
    key=["n_customers"],
    reset_to_zero=["histogram_ptr"],
)
@triton.jit
def _build_histogram_kernel(
    c_custkey_ptr,
    counts_ptr,
    histogram_ptr,
    n_customers,
    max_count,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Build histogram of order counts.
    For each customer, read their order count and increment histogram[count].
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    
    custkeys = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    
    for i in tl.static_range(BLOCK_SIZE):
        idx = pid * BLOCK_SIZE + i
        if idx < n_customers:
            key = tl.load(c_custkey_ptr + idx)
            if key > 0:
                cnt = tl.load(counts_ptr + key)
                if cnt <= max_count:
                    tl.atomic_add(histogram_ptr + cnt, 1)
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
    counts: torch.Tensor,
    max_custkey: int,
) -> None:
    """Launch kernel to count orders per customer."""
    n_orders = o_custkey.numel()
    if n_orders == 0:
        return
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._count_orders_kernel[grid](
        o_custkey,
        counts,
        n_orders,
        max_custkey,
    )


def _launch_build_histogram(
    c_custkey: torch.Tensor,
    counts: torch.Tensor,
    histogram: torch.Tensor,
    max_count: int,
) -> None:
    """Launch kernel to build histogram of order counts."""
    n_customers = c_custkey.numel()
    if n_customers == 0:
        return
    grid = lambda meta: (triton.cdiv(n_customers, meta["BLOCK_SIZE"]),)
    _K._build_histogram_kernel[grid](
        c_custkey,
        counts,
        histogram,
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
    1. _count_orders_kernel: Count orders per customer via atomic adds
    2. _build_histogram_kernel: Build histogram of counts via atomic adds
    
    This fuses scatter operations into GPU kernels, reducing HBM traffic
    and kernel launch overhead vs. multiple torch eager operations.
    
    Args:
        c_custkey: Customer keys tensor (int64)
        o_custkey_filtered: Filtered order customer keys (int64)
        num_customers: Maximum customer key value
    
    Returns:
        Tuple of (c_count values, custdist counts) sorted by custdist DESC, c_count DESC
    """
    device = c_custkey.device
    
    # Allocate customer order counts array (indexed by customer key)
    customer_order_counts = torch.zeros(
        num_customers + 1, dtype=torch.int64, device=device
    )
    
    # Step 1: Count orders per customer using Triton kernel
    _launch_count_orders(o_custkey_filtered, customer_order_counts, num_customers)
    
    # Step 2: Gather order counts for each customer (LEFT OUTER JOIN semantics)
    c_count = customer_order_counts[c_custkey]
    
    # Step 3: Build histogram of counts using Triton kernel
    max_count = int(c_count.max().item()) if c_count.numel() > 0 else 0
    max_count = max(max_count, 1)
    
    count_histogram = torch.zeros(
        max_count + 1, dtype=torch.int64, device=device
    )
    
    _launch_build_histogram(c_custkey, customer_order_counts, count_histogram, max_count)
    
    # Step 4: Extract non-zero histogram entries
    nonzero_mask = count_histogram > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=True)[0]
    custdist = count_histogram[unique_counts]
    
    # Step 5: Sort by custdist DESC, then c_count DESC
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
        - cuDF: String filtering on o_comment (strings handled efficiently in cuDF)
        - Triton GPU kernels:
          * _count_orders_kernel: Fused order counting with atomic adds
          * _build_histogram_kernel: Fused histogram building with atomic adds
        - Benefits: Reduced HBM traffic via fusion, fewer kernel launches,
          compiled GPU code for memory-bound scan operations
        
        The hot path (order counting and histogram building) runs on GPU
        via Triton kernels, avoiding multiple torch eager operations.
    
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
