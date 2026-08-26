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
def _q13_histogram_kernel(
    c_count_ptr,
    histogram_ptr,
    n_elements,
    max_count,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Build histogram of c_count values using atomic_add.
    Each block scans a chunk and atomically increments histogram bins.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    count_val = tl.load(c_count_ptr + offs, mask=mask, other=0)
    tl.atomic_add(histogram_ptr + count_val, 1, mask=mask)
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
    Core query logic for TPC-H Q13 using efficient PyTorch operations.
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
    
    # Step 3: Sort by custdist DESC, c_count DESC using composite key
    max_count = histogram.numel() - 1
    idx = torch.arange(max_count + 1, device=device, dtype=torch.int64)
    # Composite key: (max_count+1) * custdist + c_count, then sort descending
    composite = histogram.float() * (max_count + 1) + idx.float()
    sort_idx = torch.argsort(composite, descending=True)
    
    # Filter out zero counts after sorting
    sorted_hist = histogram[sort_idx]
    sorted_idx = idx[sort_idx]
    
    # Keep only non-zero entries
    mask = sorted_hist > 0
    return sorted_idx[mask], sorted_hist[mask]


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
        Uses cuDF for string filtering, PyTorch scatter_add for counting,
        bincount for histogram, and composite key sort for ordering.
    
    Args:
        tables: Dictionary containing 'customer' and 'orders' cudf DataFrames
        comment_pattern: SQL LIKE pattern (default '%special%requests%')
    
    Returns:
        cudf DataFrame with columns ('c_count', 'custdist') sorted as per query
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Convert SQL LIKE pattern to regex
    regex_pattern = comment_pattern.replace("%", ".*")
    
    # Filter orders using cuDF string operations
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
        "c_count": c_count_t.to("cpu"),
        "custdist": custdist_t.to("cpu"),
    })
