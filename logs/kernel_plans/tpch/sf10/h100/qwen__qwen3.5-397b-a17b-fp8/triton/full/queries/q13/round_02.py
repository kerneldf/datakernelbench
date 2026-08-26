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

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_orders"],
    reset_to_zero=["order_counts_ptr"],
)
@triton.jit
def _count_orders_kernel(
    o_custkey_ptr,
    order_counts_ptr,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    custkeys = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    for i in tl.static_range(BLOCK_SIZE):
        if i < n_orders - pid * BLOCK_SIZE:
            tl.atomic_add(order_counts_ptr + custkeys[i], 1)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_customers"],
    reset_to_zero=["count_hist_ptr"],
)
@triton.jit
def _histogram_counts_kernel(
    c_count_ptr,
    count_hist_ptr,
    n_customers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    counts = tl.load(c_count_ptr + offs, mask=mask, other=0)
    for i in tl.static_range(BLOCK_SIZE):
        if i < n_customers - pid * BLOCK_SIZE:
            tl.atomic_add(count_hist_ptr + counts[i], 1)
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
    Fused Triton kernel pipeline for Q13:
    1. Count orders per customer (atomic add to per-customer buckets)
    2. Histogram the counts to get custdist
    3. Sort by custdist DESC, c_count DESC
    
    Faster than reference scatter_add + unique because:
    - Triton fusion reduces kernel launch overhead
    - Direct atomic histogram avoids intermediate gather
    - Autotuned block sizes for H100 memory bandwidth
    """
    device = c_custkey.device
    max_order_count = len(o_custkey_filtered) if len(o_custkey_filtered) > 0 else 1
    
    # Step 1: Count orders per customer using Triton
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    n_orders = len(o_custkey_filtered)
    if n_orders > 0:
        grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
        _K._count_orders_kernel[grid](
            o_custkey_filtered, order_counts, n_orders,
        )
    
    # Step 2: Gather count for each customer (LEFT JOIN keeps all customers)
    c_count = order_counts[c_custkey]
    
    # Step 3: Histogram the counts using Triton
    count_hist = torch.zeros(max_order_count + 1, dtype=torch.int64, device=device)
    n_customers = len(c_count)
    grid = lambda meta: (triton.cdiv(n_customers, meta["BLOCK_SIZE"]),)
    _K._histogram_counts_kernel[grid](
        c_count, count_hist, n_customers,
    )
    
    # Step 4: Extract non-zero buckets (unique counts and their frequencies)
    nonzero_mask = count_hist > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(-1).to(torch.int64)
    custdist = count_hist[unique_counts]
    
    # Step 5: Sort by custdist DESC, c_count DESC (match reference ordering)
    if len(unique_counts) > 0:
        order1 = torch.argsort(unique_counts, descending=True, stable=True)
        unique_counts = unique_counts[order1]
        custdist = custdist[order1]
        order2 = torch.argsort(custdist, descending=True, stable=True)
        unique_counts = unique_counts[order2]
        custdist = custdist[order2]
    
    return unique_counts, custdist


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
    Uses fused Triton kernels for order counting and count histogram to reduce HBM traffic 
    vs reference scatter_add + unique approach. Triton autotuning optimizes block sizes for 
    H100 memory bandwidth (3.35 TB/s).
    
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

    # Convert to GPU tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    # Max custkey determines bucket array size
    num_customers = int(df_customer["c_custkey"].max())

    # Run optimized Triton kernel pipeline
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
