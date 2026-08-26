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

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q13_histogram_kernel(
    c_count_ptr,
    out_ptr,
    n_elements,
    max_count,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Build histogram of c_count values using atomic_add.
    c_count values are in [0, max_count].
    Each thread block scans a chunk and atomically increments histogram bins.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    count_val = tl.load(c_count_ptr + offs, mask=mask, other=0)
    # For each lane, atomically add 1 to the histogram bin for this count
    tl.atomic_add(out_ptr + count_val, 1, mask=mask)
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


def _build_histogram_triton(
    c_count: torch.Tensor,
    max_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build histogram of c_count values using fused Triton kernel.
    
    Args:
        c_count: Tensor of customer order counts (int64)
        max_count: Maximum value in c_count
    
    Returns:
        Tuple of (unique_values, histogram_counts) tensors
    """
    n = c_count.numel()
    histogram = torch.zeros(max_count + 1, dtype=torch.int64, device=c_count.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._q13_histogram_kernel[grid](
        c_count,
        histogram,
        n,
        max_count,
    )
    
    # Filter non-zero entries
    mask = histogram > 0
    unique_vals = torch.arange(max_count + 1, device=c_count.device, dtype=torch.int64)[mask]
    counts = histogram[mask]
    
    return unique_vals, counts


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic for TPC-H Q13.
    
    Args:
        c_custkey: All customer keys (1-based indexing)
        o_custkey_filtered: Order customer keys after string filter
        num_customers: Maximum customer key value
    
    Returns:
        Tuple of (c_count, custdist) sorted by custdist DESC, c_count DESC
    """
    # Step 1: Count orders per customer using scatter_add
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    ones = torch.ones_like(o_custkey_filtered, dtype=torch.int64)
    order_counts.scatter_add_(0, o_custkey_filtered.to(torch.int64), ones)
    
    # Gather counts for each customer
    c_count = order_counts[c_custkey.to(torch.int64)]
    
    # Step 2: Build histogram using Triton kernel
    max_count = int(c_count.max().item())
    unique_counts, custdist = _build_histogram_triton(c_count, max_count)
    
    # Step 3: Sort by custdist DESC, c_count DESC
    # First sort by c_count DESC (stable to maintain original order for ties)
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
        Determines distribution of customers by number of orders that don't
        contain the pattern '%special%requests%' in their comment.
        Uses cuDF for string filtering and PyTorch/Triton for GPU-accelerated
        aggregation and histogram computation.
    
    Performance Strategy:
        - cuDF handles the string NOT LIKE filter on orders
        - PyTorch scatter_add efficiently counts orders per customer
        - Triton kernel builds histogram in a single fused pass with atomic_add
        - Host-side torch.sort handles the final ordering
    
    Args:
        tables: Dictionary containing 'customer' and 'orders' cudf DataFrames
        comment_pattern: SQL LIKE pattern (default '%special%requests%')
    
    Returns:
        cudf DataFrame with columns ('c_count', 'custdist') sorted as per query
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Filter orders using cuDF string operations
    regex_pattern = comment_pattern.replace("%", ".*")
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
    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
