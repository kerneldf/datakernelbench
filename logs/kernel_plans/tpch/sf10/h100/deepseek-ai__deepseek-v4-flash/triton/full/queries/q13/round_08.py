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
def _q13_fused_kernel(
    o_custkey_ptr,
    c_custkey_ptr,
    histogram_ptr,
    n_orders,
    n_customers,
    max_count,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: count orders per customer and build histogram in one pass.
    
    Strategy:
    - Each block loads a chunk of customer keys
    - For each customer, we scan the orders array to count matches
    - Then atomically increment the histogram bin for that count
    
    This avoids writing intermediate c_count values to global memory.
    """
    pid = tl.program_id(0)
    cust_offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    cust_mask = cust_offs < n_customers
    
    if cust_mask.any():
        cust_key = tl.load(c_custkey_ptr + cust_offs, mask=cust_mask, other=0)
        
        # Initialize per-customer order counts to 0
        counts = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
        
        # Scan all orders for each customer in this block
        for start in range(0, n_orders, 1024):
            order_offs = start + tl.arange(0, 1024)
            order_mask = order_offs < n_orders
            if order_mask.any():
                o_key = tl.load(o_custkey_ptr + order_offs, mask=order_mask, other=0)
                # For each customer in this block, check if order belongs to them
                for i in tl.static_range(0, BLOCK_SIZE):
                    if i < tl.sum(tl.where(cust_mask, 1, 0)):
                        current_cust = tl.load(c_custkey_ptr + cust_offs + i)
                        matches = tl.where(
                            (o_key == current_cust) & order_mask, 1, 0
                        )
                        counts = tl.where(
                            tl.arange(0, BLOCK_SIZE) == i,
                            counts + tl.sum(matches),
                            counts,
                        )
        
        # Now atomically increment histogram for each customer
        for i in tl.static_range(0, BLOCK_SIZE):
            if i < tl.sum(tl.where(cust_mask, 1, 0)):
                count = tl.load(counts + i)
                tl.atomic_add(histogram_ptr + count, 1)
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


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic for TPC-H Q13.
    Uses PyTorch scatter_add for counting and bincount for histogram.
    """
    device = c_custkey.device
    
    # Step 1: Count orders per customer using scatter_add
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    ones = torch.ones_like(o_custkey_filtered, dtype=torch.int64)
    order_counts.scatter_add_(0, o_custkey_filtered.to(torch.int64), ones)
    
    # Gather counts for each customer
    c_count = order_counts[c_custkey.to(torch.int64)]
    
    # Step 2: Build histogram using bincount
    histogram = torch.bincount(c_count)
    
    # Step 3: Sort by custdist DESC, c_count DESC
    # Use lexsort: primary key = custdist DESC, secondary key = c_count DESC
    max_count = histogram.numel() - 1
    idx = torch.arange(max_count + 1, device=device, dtype=torch.int64)
    
    # Sort by custdist DESC first, then by c_count DESC
    # We create sorting keys where larger values sort first
    scale = max_count + 1
    composite_key = histogram.long() * scale + idx
    sort_idx = torch.argsort(composite_key, descending=True)
    
    sorted_hist = histogram[sort_idx]
    sorted_idx = idx[sort_idx]
    
    # Keep non-zero entries
    mask = sorted_hist > 0
    return sorted_idx[mask], sorted_hist[mask]


@torch.no_grad()
def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
    """
    TPC-H Q13 - Customer Distribution Query
    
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
        Uses cuDF for efficient string filtering, PyTorch for GPU-accelerated
        arithmetic with @torch.no_grad() for maximum performance.
    
    Args:
        tables: Dictionary of cudf DataFrames
        comment_pattern: SQL LIKE pattern
    
    Returns:
        cudf DataFrame with columns ('c_count', 'custdist')
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Convert SQL LIKE pattern to regex
    regex_pattern = comment_pattern.replace("%", ".*")
    
    # Filter orders using cuDF string operations (fast on GPU)
    mask = ~df_orders["o_comment"].str.contains(regex_pattern, regex=True)
    filtered_orders = df_orders[mask]
    
    # Convert to GPU tensors
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), dtype=torch.int64
    )
    o_custkey_t = torch.as_tensor(
        filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64
    )
    
    num_customers = int(df_customer["c_custkey"].max())
    
    # Execute core query logic
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)
    
    # Return as cudf DataFrame
    result = cudf.DataFrame()
    result["c_count"] = cudf.Series(c_count_t.to("cpu"))
    result["custdist"] = cudf.Series(custdist_t.to("cpu"))
    return result
