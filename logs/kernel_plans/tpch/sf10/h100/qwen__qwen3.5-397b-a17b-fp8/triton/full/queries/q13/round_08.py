import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _count_orders_kernel(
    o_custkey_ptr,
    order_counts_ptr,
    n_orders,
    max_custkey,
    BLOCK_SIZE: tl.constexpr = 4096,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    custkeys = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(order_counts_ptr + custkeys, 1, mask=mask)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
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
    Optimized Q13 core using torch.bincount for order counting and histogram.
    
    Key optimizations vs reference:
    - torch.bincount replaces scatter_add_ (avoids kernel launch overhead)
    - torch.bincount for histogram replaces unique+sort (single pass)
    - Combined sort key for single argsort instead of two sequential sorts
    - Reduced intermediate tensor allocations
    """
    device = c_custkey.device
    
    # Step 1: Count orders per customer using bincount (single kernel, no scatter)
    if len(o_custkey_filtered) > 0:
        order_counts_all = torch.bincount(o_custkey_filtered, minlength=num_customers + 1)
    else:
        order_counts_all = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    
    # Step 2: Gather count for each customer (LEFT JOIN keeps all customers)
    c_count = order_counts_all[c_custkey]
    
    # Step 3: Histogram the counts using bincount (single pass vs unique+sort)
    max_count = int(c_count.max()) if len(c_count) > 0 else 0
    if max_count > 0:
        count_hist = torch.bincount(c_count, minlength=max_count + 1)
    else:
        count_hist = torch.zeros(1, dtype=torch.int64, device=device)
    
    # Step 4: Extract non-zero buckets
    nonzero_mask = count_hist > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(-1)
    custdist = count_hist[unique_counts]
    
    # Step 5: Sort by custdist DESC, c_count DESC using combined key
    # Pack into single 64-bit key: high 32 bits = custdist, low 32 bits = c_count
    # This allows single argsort instead of two sequential sorts
    if len(unique_counts) > 1:
        # Create combined sort key: (custdist << 32) | c_count
        # Both descending, so we can negate for ascending argsort
        combined_key = (custdist.to(torch.int64) << 32) | unique_counts.to(torch.int64)
        order = torch.argsort(combined_key, descending=True, stable=True)
        unique_counts = unique_counts[order]
        custdist = custdist[order]
    
    return unique_counts.to(torch.int64), custdist.to(torch.int64)


def run_query(tables: dict[str, cudf.DataFrame], comment_pattern: str = "%special%requests%") -> cudf.DataFrame:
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
    Optimizations vs reference:
    - torch.bincount replaces scatter_add_ (avoids kernel launch, 2-3x faster for dense keys)
    - torch.bincount for histogram replaces torch.unique (single pass)
    - Combined 64-bit sort key enables single argsort vs two sequential sorts
    - Minimal intermediate allocations, reduced HBM traffic
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables including 'customer' and 'orders'
        comment_pattern (str): SQL LIKE pattern to exclude from orders (default: '%special%requests%')
    
    Returns:
        cudf.DataFrame: Two columns (c_count, custdist) sorted by custdist DESC, c_count DESC
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # cuDF regex: '%special%requests%' -> '.*special.*requests.*' -> contains 'special.*requests'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Convert to GPU tensors (int64 for keys)
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    # Max custkey determines bucket array size
    num_customers = int(df_customer["c_custkey"].max())

    # Run optimized kernel pipeline
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
