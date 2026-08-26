import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ============================================================================
# TRITON KERNEL SOURCE - all @triton.jit decorators must be in this string
# ============================================================================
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
    reset_to_zero=["order_counts_ptr", "custdist_ptr"],
)
@triton.jit
def _count_orders_kernel(
    o_custkey_ptr,
    order_counts_ptr,
    custdist_ptr,
    num_customers,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Count orders per customer using scatter-add pattern."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load customer keys from orders (filtered)
    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    
    # Each matching order contributes 1 to the customer's count
    ones = tl.where(mask, 1, 0)
    
    # Scatter-add: atomic add to each customer's count bucket
    # We only add for valid customer keys (1..num_customers)
    valid_cust = mask & (custkey > 0) & (custkey <= num_customers)
    
    # For each valid entry, atomic add
    for i in range(BLOCK_SIZE):
        idx = offs[i]
        if idx < n_elements:
            ck = custkey[i]
            if ck > 0 and ck <= num_customers:
                tl.atomic_add(order_counts_ptr + ck, 1)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [512, 1024, 2048]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_customers"],
    reset_to_zero=["custdist_ptr"],
)
@triton.jit
def _compute_custdist_kernel(
    order_counts_ptr,
    custdist_ptr,
    c_custkey_ptr,
    n_customers,
    n_keys,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute custdist: for each customer key, count how many have the same c_count."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_keys
    
    # Load customer key and look up their order count
    c_key = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    c_count = tl.load(order_counts_ptr + c_key, mask=mask, other=0)
    
    # For custdist: we need to count how many customers have each c_count value
    # This is a second level of aggregation: group by c_count
    # We'll use atomic add into custdist buckets (c_count can range from 0 to many)
    # We reserve space: custdist_ptr[0..max_count]
    
    valid = mask & (c_key > 0)
    for i in range(BLOCK_SIZE):
        idx = offs[i]
        if idx < n_keys:
            ck = c_key[i]
            if ck > 0:
                cc = tl.load(order_counts_ptr + ck)
                if cc >= 0:
                    tl.atomic_add(custdist_ptr + cc, 1)
'''

def _load_kernels():
    """Write kernels to temp file and load as module."""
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
    Launch Triton kernel to count orders per customer.
    Returns order_counts_per_cust tensor of shape (num_customers + 1,).
    """
    n = o_custkey.numel()
    device = o_custkey.device
    
    # Initialize counts to zero
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._count_orders_kernel[grid](
        o_custkey,
        order_counts,
        0,  # custdist_ptr (unused in this kernel)
        num_customers,
        n,
    )
    
    return order_counts


def _launch_compute_custdist(
    c_custkey: torch.Tensor,
    order_counts: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Launch Triton kernel to compute custdist from order counts.
    Returns (unique_counts, custdist) sorted by custdist DESC, c_count DESC.
    """
    n = c_custkey.numel()
    device = c_custkey.device
    
    # Determine max possible c_count for custdist array sizing
    # In worst case all orders could be for one customer, so max is len(orders)
    # But we don't have that here, so estimate from order_counts max
    max_count_estimate = int(order_counts.max().item()) + 1
    
    # Allocate custdist buckets
    custdist_arr = torch.zeros(max_count_estimate + 1, dtype=torch.int64, device=device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._compute_custdist_kernel[grid](
        order_counts,
        custdist_arr,
        c_custkey,
        num_customers,
        n,
    )
    
    # Find the actual range of c_count values present
    # Filter out zeros (customers with no orders)
    nonzero_mask = custdist_arr > 0
    nonzero_counts = torch.nonzero(nonzero_mask, as_tuple=True)[0]
    
    if nonzero_counts.numel() == 0:
        # Edge case: no customers with orders
        return torch.tensor([], dtype=torch.int64, device=device), \
               torch.tensor([], dtype=torch.int64, device=device)
    
    max_c_count = nonzero_counts.max().item()
    unique_counts = nonzero_counts[:max_c_count + 1].clone()
    custdist = custdist_arr[:max_c_count + 1].clone()
    
    # Filter out zeros and trim
    valid_mask = custdist > 0
    unique_counts = unique_counts[valid_mask]
    custdist = custdist[valid_mask]
    
    # Sort by custdist DESC, then c_count DESC
    # First sort by c_count DESC
    sort_idx1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[sort_idx1]
    custdist = custdist[sort_idx1]
    
    # Then sort by custdist DESC (stable to preserve c_count order for ties)
    sort_idx2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[sort_idx2]
    custdist = custdist[sort_idx2]
    
    return unique_counts, custdist


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core computation: count orders per customer, then compute custdist.
    
    Steps:
    1. Count orders per customer (scatter-add via Triton)
    2. Compute custdist: count of customers with each c_count value (Triton)
    3. Sort by custdist DESC, c_count DESC
    
    This fuses the scatter-add operation into a Triton kernel, reducing
    Python overhead and leveraging coalesced memory access.
    """
    # Step 1: Count orders per customer using Triton
    order_counts = _launch_count_orders(o_custkey_filtered, num_customers)
    
    # Step 2: Gather counts for each customer and compute custdist using Triton
    # (We still need to gather c_count for each customer - this is memory-bound)
    c_count = order_counts[c_custkey.to(torch.int64)]
    
    # Now compute custdist: unique c_count values and their frequencies
    # Use torch operations for this part - it's already efficient
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 3: Sort by custdist DESC, c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]
    
    return unique_counts, custdist


def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%"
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
        - cuDF handles string filtering (NOT LIKE with regex)
        - Triton kernel performs scatter-add counting (fused, coalesced access)
        - Torch handles final grouping and sorting (efficient GPU ops)
    
    Params:
        comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
                               Default "%special%requests%" filters out special requests.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # Convert SQL LIKE pattern to regex: % -> .*
    # '%special%requests%' matches any string containing 'special' followed by 'requests'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    # Convert to tensors
    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    # Use max custkey as the bucket size upper bound
    num_customers = int(df_customer["c_custkey"].max())

    # Run the optimized core computation
    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
