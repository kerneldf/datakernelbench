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
        triton.Config({"BLOCK_SIZE": bs, "num_warps": w, "num_stages": s})
        for bs in [4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["histogram_ptr"],
)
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
    c_count values are in [0, max_count].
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
    Core query logic for TPC-H Q13.
    Uses efficient PyTorch scatter_add for counting and Triton for histogram.
    
    Args:
        c_custkey: All customer keys (1-based indexing)
        o_custkey_filtered: Order customer keys after string filter
        num_customers: Maximum customer key value
    
    Returns:
        Tuple of (c_count, custdist) sorted by custdist DESC, c_count DESC
    """
    device = c_custkey.device
    
    # Step 1: Count orders per customer using scatter_add (fastest for this pattern)
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    ones = torch.ones_like(o_custkey_filtered, dtype=torch.int64)
    order_counts.scatter_add_(0, o_custkey_filtered.to(torch.int64), ones)
    
    # Gather counts for each customer
    c_count = order_counts[c_custkey.to(torch.int64)]
    
    # Step 2: Build histogram using Triton kernel for speed
    max_count = int(c_count.max().item())
    if max_count > 0:
        histogram = torch.zeros(max_count + 1, dtype=torch.int64, device=device)
        n_elements = c_count.numel()
        grid_hist = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
        _K._q13_histogram_kernel[grid_hist](
            c_count,
            histogram,
            n_elements,
            max_count,
        )
        
        # Filter non-zero entries
        mask = histogram > 0
        unique_counts = torch.arange(max_count + 1, device=device, dtype=torch.int64)[mask]
        custdist = histogram[mask]
    else:
        unique_counts = torch.zeros(1, dtype=torch.int64, device=device)
        custdist = torch.tensor([c_count.numel()], dtype=torch.int64, device=device)
    
    # Step 3: Sort by custdist DESC, c_count DESC
    # Combined sort using lexsort
    sort_idx = torch.argsort(
        custdist.float() * (max_count + 1) + unique_counts.float(),
        descending=True,
    )
    unique_counts = unique_counts[sort_idx]
    custdist = custdist[sort_idx]
    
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
        Uses cuDF for string filtering, PyTorch scatter_add for counting,
        Triton for histogram computation, and combined sort for ordering.
    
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
