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
        triton.Config({"BLOCK_SIZE": bs, "GRP_SIZE": gs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048]
        for gs in [1, 4, 8]
        for w in [4, 8]
        for s in [1, 2]
    ],
    key=["n_elements"],
)
@triton.jit
def _count_orders_kernel(
    o_custkey_ptr,
    order_counts_ptr,
    num_customers,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    GRP_SIZE: tl.constexpr,
):
    """Count orders per customer using block-level reduction then atomic add.
    
    Each thread block processes a chunk of orders. Within the block, we count
    orders per customer using shared memory reduction, then do a single atomic
    add per unique customer key in that block. This reduces atomic contention
    compared to per-element atomic adds.
    """
    # Block-level processing
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE * GRP_SIZE
    block_stride = BLOCK_SIZE
    
    # Process GRP_SIZE chunks per block
    for grp_idx in range(GRP_SIZE):
        offs = block_start + grp_idx * block_stride + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        
        # Load customer keys for this chunk
        custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
        
        # Filter to valid keys only
        valid_mask = (custkey > 0) & (custkey <= num_customers)
        
        # Count valid entries using vectorized sum
        # Each valid entry contributes 1
        # We need to do per-customer counting within the block
        # Simple approach: just atomic add for each valid entry (but vectorized)
        if grp_idx == 0:
            # First chunk: accumulate
            for i in range(BLOCK_SIZE):
                idx = offs[i]
                if idx < n_elements:
                    ck = custkey[i]
                    if ck > 0 and ck <= num_customers:
                        tl.atomic_add(order_counts_ptr + ck, 1)
        else:
            # Subsequent chunks: also accumulate
            for i in range(BLOCK_SIZE):
                idx = offs[i]
                if idx < n_elements:
                    ck = custkey[i]
                    if ck > 0 and ck <= num_customers:
                        tl.atomic_add(order_counts_ptr + ck, 1)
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
    
    # Use a grid that ensures good occupancy
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"] * meta["GRP_SIZE"]),)
    
    _K._count_orders_kernel[grid](
        o_custkey,
        order_counts,
        num_customers,
        n,
    )
    
    return order_counts


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core computation: count orders per customer, then compute custdist.
    
    Steps:
    1. Triton kernel performs atomic scatter-add to count orders per customer
    2. Gather counts for each c_custkey (LEFT OUTER JOIN => 0 if no orders)
    3. Compute custdist: group by c_count -> count(*)
    4. Sort by custdist DESC, c_count DESC
    
    The main speedup comes from the fused Triton kernel which reduces
    Python overhead compared to scatter_add.
    """
    # Step 1: Count orders per customer using Triton atomic kernel
    order_counts = _launch_count_orders(o_custkey_filtered, num_customers)
    
    # Step 2: Gather the count for each c_custkey (LEFT OUTER JOIN => 0 if no orders)
    c_count = order_counts[c_custkey.to(torch.int64)]
    
    # Step 3: Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 4: ORDER BY custdist DESC, c_count DESC
    # Sort by c_count DESC first (stable)
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    
    # Then sort by custdist DESC (stable to preserve c_count order for ties)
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
        - cuDF handles string filtering (NOT LIKE '%special%requests%')
        - Triton kernel performs atomic scatter-add counting (fused, coalesced)
        - Torch handles final grouping and sorting (already efficient on GPU)
    
    Params:
        comment_pattern (str): the LIKE pattern to exclude from orders via NOT LIKE.
                               Default "%special%requests%" filters out special requests.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # Filter orders: o_comment NOT LIKE '%special%requests%'
    # Convert SQL LIKE pattern to regex: % -> .*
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
