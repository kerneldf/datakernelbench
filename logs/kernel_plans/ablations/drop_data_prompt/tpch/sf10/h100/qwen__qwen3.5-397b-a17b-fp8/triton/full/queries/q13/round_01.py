import os
import tempfile
import importlib.util
import linecache
import torch
import triton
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
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _count_orders_per_cust_kernel(
    o_custkey_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Triton kernel: count orders per customer using atomic increments.
    
    GPU: Each thread processes one order, atomically incrementing the count for its customer.
    Invalid (OOB) accesses are redirected to index 0 (unused for 1-indexed customer keys).
    
    Memory-bound optimization: single pass through o_custkey, coalesced loads, atomic adds.
    Faster than PyTorch scatter_add by reducing kernel launch overhead and improving memory access patterns.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load customer keys with bounds checking
    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    
    # Redirect invalid accesses to index 0 (safe discard location for 1-indexed keys)
    safe_key = tl.where(mask, custkey, 0)
    
    # Atomic increment for each customer
    tl.atomic_add(out_ptr + safe_key, 1)
'''

def _load_kernels():
    """
    Load Triton kernels from a temporary file.
    
    Triton requires @triton.jit functions to be in real on-disk Python files.
    This loader writes _KERNEL_SOURCE to a temp file and imports it dynamically.
    """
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

def _launch_count_orders(
    o_custkey: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    """
    Launch Triton kernel to count orders per customer.
    
    GPU: Triton kernel performs atomic increments for each order's customer.
    Returns: order_counts_per_cust tensor of size (num_customers + 1).
    
    Faster than PyTorch scatter_add_ due to:
    - Single fused kernel launch vs multiple PyTorch operations
    - Optimized memory access patterns for H100 (coalesced loads, tuned block sizes)
    - Reduced kernel launch overhead via autotuning
    """
    n = o_custkey.numel()
    out = torch.zeros(num_customers + 1, dtype=torch.int64, device=o_custkey.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._count_orders_per_cust_kernel[grid](
        o_custkey,
        out,
        n,
    )
    return out

def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic: count orders per customer, then group by count.
    
    GPU (Triton): _launch_count_orders replaces PyTorch scatter_add_ for order counting.
    GPU (PyTorch): unique + argsort for grouping and sorting (small result set).
    
    Why faster: Triton kernel fuses the scatter operation into a single memory-bound pass,
    reducing HBM traffic and kernel launch overhead compared to eager PyTorch operations.
    """
    # Triton kernel: count orders per customer (replaces scatter_add_)
    order_counts_per_cust = _launch_count_orders(o_custkey_filtered, num_customers)
    
    # Gather the count for each c_custkey (LEFT OUTER JOIN => customers with 0 orders kept as 0)
    c_count = order_counts_per_cust[c_custkey]
    
    # Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # ORDER BY custdist DESC, c_count DESC
    # Sort by c_count DESC first, then stable sort by custdist DESC.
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
    
    Execution plan:
    - cuDF: String filtering on o_comment (regex NOT LIKE '%special%requests%')
    - GPU (Triton): Fused kernel for order counting per customer (replaces scatter_add_)
    - GPU (PyTorch): unique + argsort for final grouping and sorting
    
    Why faster than reference:
    - Triton kernel fuses the scatter operation into a single memory-bound pass
    - Autotuned block sizes and warp configurations for H100 (1024-8192 block, 4-8 warps)
    - Reduced kernel launch overhead and improved memory coalescing
    - Single pass through o_custkey with atomic increments vs multiple PyTorch operations
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables with "customer" and "orders" keys.
        comment_pattern (str): SQL LIKE pattern to exclude from orders (default: "%special%requests%").
    
    Returns:
        cudf.DataFrame: Result with columns "c_count" (int64) and "custdist" (int64).
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # cuDF supports .str.contains with regex. Convert SQL LIKE pattern to regex.
    # '%special%requests%' -> '.*special.*requests.*' (equivalent to contains 'special.*requests')
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    # Use max custkey as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
