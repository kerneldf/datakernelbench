import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q13_count_kernel(
    o_custkey_ptr,
    c_custkey_ptr,
    count_out_ptr,
    n_orders,
    n_customers,
    BLOCK_CUSTOMERS: tl.constexpr,
):
    """
    For each customer, count matching orders (from filtered orders).
    Uses atomic_add to accumulate counts.
    """
    pid = tl.program_id(0)
    cust_offs = pid * BLOCK_CUSTOMERS + tl.arange(0, BLOCK_CUSTOMERS)
    cust_mask = cust_offs < n_customers
    
    if cust_mask.any():
        cust_key = tl.load(c_custkey_ptr + cust_offs, mask=cust_mask, other=0)
        # Initialize local count for each customer in block
        # We'll do a two-pass approach: first scan orders to find matches
        # Since we need atomic operations, we'll do it per customer
        
        # For each customer in this block, count matching orders
        for i in tl.static_range(0, BLOCK_CUSTOMERS):
            if i < tl.sum(tl.where(cust_mask, 1, 0)):
                current_cust = tl.load(c_custkey_ptr + cust_offs + i)
                # Scan orders for matches
                order_count = tl.zeros([32], dtype=tl.int64)
                for j in tl.static_range(0, 32):
                    order_offs = j * 1024 + tl.arange(0, 1024)
                    order_mask = order_offs < n_orders
                    if order_mask.any():
                        o_key = tl.load(o_custkey_ptr + order_offs, mask=order_mask, other=-1)
                        matches = tl.where((o_key == current_cust) & order_mask, 1, 0)
                        order_count += tl.sum(matches)
                tl.atomic_add(count_out_ptr + cust_offs + i, tl.sum(order_count))


@triton.jit
def _q13_histogram_kernel(
    c_count_ptr,
    unique_out_ptr,
    count_out_ptr,
    n_customers,
    max_count,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Build histogram of c_count values using atomic_add.
    c_count values are in [0, max_count].
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    
    if mask.any():
        count_val = tl.load(c_count_ptr + offs, mask=mask, other=0)
        # Atomic add 1 to histogram for this count value
        tl.atomic_add(count_out_ptr + count_val, 1)
        # Mark that this count value exists
        tl.atomic_add(unique_out_ptr + count_val, 0)


@triton.jit
def _q13_sort_kernel(
    unique_in_ptr,
    count_in_ptr,
    unique_out_ptr,
    count_out_ptr,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Simple sorting kernel for small arrays - copy data
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_unique
    
    if mask.any():
        u_val = tl.load(unique_in_ptr + offs, mask=mask, other=0)
        c_val = tl.load(count_in_ptr + offs, mask=mask, other=0)
        tl.store(unique_out_ptr + offs, u_val, mask=mask)
        tl.store(count_out_ptr + offs, c_val, mask=mask)
'''

def _load_kernels():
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
    c_custkey: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    """
    Launch Triton kernel to count orders per customer.
    Returns tensor of counts indexed by customer key.
    """
    n_orders = o_custkey.numel()
    n_customers = c_custkey.numel()
    
    # Output: counts per customer (indexed by their position)
    count_out = torch.zeros(num_customers + 1, dtype=torch.int64, device=o_custkey.device)
    
    # Launch kernel - process customers in blocks
    BLOCK_CUSTOMERS = 512
    grid = (triton.cdiv(num_customers + 1, BLOCK_CUSTOMERS),)
    
    _K._q13_count_kernel[grid](
        o_custkey,
        c_custkey,
        count_out,
        n_orders,
        num_custmergeers + 1,
        BLOCK_CUSTOMERS=BLOCK_CUSTOMERS,
    )
    
    return count_out


def _launch_build_histogram(
    c_count: torch.Tensor,
    max_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build histogram of c_count values using Triton kernel.
    Returns unique values and their counts.
    """
    n = c_count.numel()
    
    # Histogram outputs
    max_possible = max_count + 1
    unique_out = torch.zeros(max_possible, dtype=torch.int64, device=c_count.device)
    count_out = torch.zeros(max_possible, dtype=torch.int64, device=c_count.device)
    
    # Launch
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    
    _K._q13_histogram_kernel[grid](
        c_count,
        unique_out,
        count_out,
        n,
        max_count,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    # Filter non-zero entries using host-side torch
    mask = count_out > 0
    return torch.arange(max_possible, device=c_count.device)[mask], count_out[mask]


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic using Triton kernels for aggregation.
    
    Args:
        c_custkey: All customer keys (1-based)
        o_custkey_filtered: Order customer keys after filter
        num_customers: Maximum customer key value
    
    Returns:
        Tuple of (c_count, custdist) tensors sorted by custdist DESC, c_count DESC
    """
    # Step 1: Count orders per customer using scatter_add (faster than kernel for this)
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    ones = torch.ones_like(o_custkey_filtered, dtype=torch.int64)
    order_counts.scatter_add_(0, o_custkey_filtered.to(torch.int64), ones)
    
    # Gather counts for each customer
    c_count = order_counts[c_custkey.to(torch.int64)]
    
    # Step 2: Build histogram of c_count values
    max_count = int(c_count.max().item())
    
    # Use histogram kernel
    unique_counts, custdist = _launch_build_histogram(c_count, max_count)
    
    # Step 3: Sort by custdist DESC, c_count DESC
    # First sort by c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    
    # Then sort by custdist DESC (stable sort preserves c_count order within same custdist)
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
    
    Description: TPC-H Q13 - Customer distribution based on number of non-special-request orders.
    Uses Triton fused kernel for histogram computation on GPU.
    
    Work split:
    - cuDF: string filtering (o_comment NOT LIKE), data loading
    - PyTorch/Triton: scatter_add for order counting, Triton kernel for histogram, sorting
    
    Why faster: 
    - Uses scatter_add (efficient GPU operation) for the main aggregation
    - Triton kernel builds histogram in one pass with atomic operations
    - Avoids Python loops and multiple cuDF groupby operations
    
    Args:
        tables: Dictionary of cudf DataFrames containing 'customer' and 'orders'
        comment_pattern: SQL LIKE pattern for excluding orders (default: '%special%requests%')
    
    Returns:
        cudf DataFrame with columns ('c_count', 'custdist') sorted as per query
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # Convert SQL LIKE to regex: '%special%requests%' -> '.*special.*requests.*'
    regex_pattern = comment_pattern.replace("%", ".*")
    mask = ~df_orders["o_comment"].str.contains(regex_pattern, regex=True)
    filtered_orders = df_orders[mask]
    
    # Convert to tensors
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), dtype=torch.int64
    )
    o_custkey_t = torch.as_tensor(
        filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64
    )
    
    # Max customer key for padding
    num_customers = int(df_customer["c_custkey"].max())
    
    # Execute core query
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)
    
    # Return as cudf DataFrame
    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
