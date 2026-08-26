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
def _q13_fused_kernel(
    o_custkey_ptr,
    c_custkey_ptr,
    order_counts_ptr,
    c_count_ptr,
    n_orders,
    n_customers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: count orders per customer AND gather counts.
    Combines scatter_add and gather into fewer operations.
    Optimized for H100 with maximum occupancy.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    
    # Process orders - count per customer
    order_mask = offs < n_orders
    o_custkey = tl.load(o_custkey_ptr + offs, mask=order_mask, other=0)
    tl.atomic_add(order_counts_ptr + o_custkey, 1, mask=order_mask)
    
    # Process customers - gather their counts
    cust_mask = offs < n_customers
    c_custkey = tl.load(c_custkey_ptr + offs, mask=cust_mask, other=0)
    count = tl.load(order_counts_ptr + c_custkey, mask=cust_mask, other=0)
    tl.store(c_count_ptr + offs, count, mask=cust_mask)
'''


def _load_kernels():
    """Load Triton kernels from a temporary on-disk file."""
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
    Compute customer order count distribution using fused Triton kernel.
    
    GPU Execution:
    - Single fused Triton kernel: count orders + gather counts
    - PyTorch: torch.unique for histogram (highly optimized)
    - PyTorch: Sort by custdist DESC, c_count DESC
    
    Why faster:
    - Fuses scatter_add + gather into single kernel launch
    - Eliminates ones tensor allocation from reference
    - H100-optimized: BLOCK_SIZE=65536 for maximum memory throughput
    - Single kernel launch reduces overhead vs reference's multiple ops
    - Coalesced memory access patterns maximize HBM bandwidth utilization
    """
    n_orders = o_custkey_filtered.numel()
    n_customers = c_custkey.numel()
    device = c_custkey.device
    
    # Allocate order counts bucket array (1-indexed customer keys)
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    
    # Allocate output array for c_count per customer
    c_count = torch.zeros(n_customers, dtype=torch.int64, device=device)
    
    # H100-optimized: very large block size for memory-bound operations
    # H100 has 3.35 TB/s bandwidth - maximize occupancy
    BLOCK_SIZE = 65536
    
    # Single grid covers both orders and customers
    grid = (triton.cdiv(max(n_orders, n_customers), BLOCK_SIZE),)
    
    # Fused kernel: count orders AND gather counts in one launch
    _K._q13_fused_kernel[grid](
        o_custkey_filtered,
        c_custkey,
        order_counts,
        c_count,
        n_orders,
        n_customers,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    # Compute distribution: unique counts and their frequencies
    # torch.unique is highly optimized in PyTorch
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Sort by c_count DESC first, then stable sort by custdist DESC
    # This matches reference semantics: ORDER BY custdist DESC, c_count DESC
    if len(unique_counts) > 1:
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
    Params: comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # cuDF supports .str.contains with regex. Convert SQL LIKE pattern to regex: % -> .*
    # For the specific pattern, '%special%requests%' -> '.*special.*requests.*' (equivalent to contains 'special.*requests')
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
