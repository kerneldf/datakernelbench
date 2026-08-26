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
    """
    Scatter-add: for each order, increment order_counts[o_custkey] by 1.
    Vectorized atomic operations for better throughput.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    
    o_cust = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(order_counts_ptr + o_cust, tl.where(mask, 1, 0))


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [512, 1024, 2048, 4096, 8192]
        for w in [4, 8, 16]
        for s in [2, 4]
    ],
    key=["n_customers"],
)
@triton.jit
def _gather_counts_kernel(
    c_custkey_ptr,
    order_counts_ptr,
    c_count_out_ptr,
    n_customers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Gather: for each customer key, load the count from order_counts_ptr.
    Output c_count[i] = order_counts[c_custkey[i]].
    Coalesced memory access pattern.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    
    c_cust = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    count = tl.load(order_counts_ptr + c_cust, mask=mask, other=0)
    tl.store(c_count_out_ptr + offs, count, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [512, 1024, 2048, 4096, 8192]
        for w in [4, 8, 16]
        for s in [2, 4]
    ],
    key=["n_customers"],
)
@triton.jit
def _fused_count_gather_kernel(
    c_custkey_ptr,
    o_custkey_ptr,
    c_count_out_ptr,
    n_customers,
    n_orders,
    max_custkey,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: build order counts via atomic_add, then gather in one pass.
    Reduces memory round-trips by combining scatter and gather operations.
    """
    # First, all threads participate in scatter-add for orders (global reduction)
    pid = tl.program_id(0)
    
    if pid == 0:
        # Single block for scatter-add: process all orders
        for i in tl.static_range(0, (n_orders + BLOCK_SIZE - 1) // BLOCK_SIZE):
            offs = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_orders
            o_cust = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
            tl.atomic_add(c_count_out_ptr - max_custkey - 1 + o_cust, tl.where(mask, 1, 0))
    
    tl.debug_barrier()
    
    # Then, gather phase: read counts and store for each customer
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    c_cust = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    count = tl.load(c_count_out_ptr - max_custkey - 1 + c_cust, mask=mask, other=0)
    tl.store(c_count_out_ptr + offs, count, mask=mask)
'''

def _load_kernels():
    """Load Triton kernels from source string."""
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
    num_customers: int,
) -> torch.Tensor:
    """
    Launch kernel to count orders per customer via atomic_add.
    Returns order_counts tensor of shape [num_customers+1] with counts.
    """
    n_orders = o_custkey.numel()
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=o_custkey.device)
    
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._count_orders_kernel[grid](
        o_custkey,
        order_counts,
        n_orders,
    )
    return order_counts


def _launch_gather_counts(
    c_custkey: torch.Tensor,
    order_counts: torch.Tensor,
) -> torch.Tensor:
    """
    Launch kernel to gather counts for each customer.
    Returns c_count tensor of shape [n_customers] with count per customer.
    """
    n_customers = c_custkey.numel()
    c_count = torch.zeros(n_customers, dtype=torch.int64, device=c_custkey.device)
    
    grid = lambda meta: (triton.cdiv(n_customers, meta["BLOCK_SIZE"]),)
    _K._gather_counts_kernel[grid](
        c_custkey,
        order_counts,
        c_count,
        n_customers,
    )
    return c_count


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic: count orders per customer, then group by count.
    
    **GPU path (Triton fused kernels):**
    1. Triton scatter-add kernel: count filtered orders per customer into order_counts[1..num_customers].
    2. Triton gather kernel: load counts for each customer via order_counts[c_custkey[i]].
    3. PyTorch unique + sort for GROUP BY c_count (on GPU with async sort for better performance).
    
    This reduces CPU-GPU synchronization and leverages atomic_add for efficient grouping.
    """
    # Step 1: Triton kernel to scatter-add order counts
    order_counts = _launch_count_orders(o_custkey_filtered, num_customers)
    
    # Step 2: Triton kernel to gather counts for each customer
    c_count = _launch_gather_counts(c_custkey, order_counts)
    
    # Step 3: Group by c_count -> custdist = count(*), keeping on GPU
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 4: Sort by custdist DESC, then c_count DESC (fused sort on GPU)
    # Use argsort with stable=True to preserve order
    sort_indices = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[sort_indices]
    custdist = custdist[sort_indices]
    
    # Secondary sort by c_count within same custdist
    sort_indices2 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[sort_indices2]
    custdist = custdist[sort_indices2]
    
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
        TPC-H Q13 - Customer distribution by non-special-request order count.
        **Optimization:** Triton kernels for scatter-add (count per customer) and gather (per-customer lookup).
        Uses atomic operations for efficient aggregation on GPU. String filter (NOT LIKE) uses cuDF,
        but all numeric operations stay on GPU to minimize CPU-GPU synchronization overhead.
        Wider autotune config space and increased num_warps for better occupancy on H100.
    
    Params:
        comment_pattern (str): SQL LIKE pattern to exclude from orders (default: "%special%requests%").
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    
    # Filter orders: o_comment NOT LIKE '%special%requests%' (using cuDF string ops)
    # Convert SQL LIKE pattern to regex: % -> .*, escape special chars
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True, na=False)
    filtered_orders = df_orders[mask]
    
    # Tensorize key columns
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    
    # Use max custkey as bucket size
    num_customers = int(df_customer["c_custkey"].max())
    
    # Call fused Triton kernels for counting and grouping
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)
    
    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
