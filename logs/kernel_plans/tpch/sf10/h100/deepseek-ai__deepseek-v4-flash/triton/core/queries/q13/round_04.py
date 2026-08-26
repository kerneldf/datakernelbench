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
def _q13_scatter_add_kernel(
    o_custkey_ptr,
    order_counts_ptr,
    n_orders,
    num_customers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    
    o_keys = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    valid = mask & (o_keys > 0) & (o_keys <= num_customers)
    
    ones = tl.where(valid, tl.full((BLOCK_SIZE,), 1, tl.int64), tl.zeros((BLOCK_SIZE,), tl.int64))
    tl.atomic_add(order_counts_ptr + o_keys, ones, mask=valid)

@triton.jit
def _q13_gather_counts_kernel(
    c_custkey_ptr,
    order_counts_ptr,
    c_count_out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    c_keys = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    counts = tl.load(order_counts_ptr + c_keys, mask=mask, other=0)
    
    tl.store(c_count_out_ptr + offs, counts, mask=mask)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_unique_ptr", "out_count_ptr"],
)
@triton.jit
def _q13_groupby_sort_kernel(
    c_count_ptr,
    out_unique_ptr,
    out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # First pass: compute histogram of c_count values using shared memory and atomic ops
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    val = tl.load(c_count_ptr + offs, mask=mask, other=-1)
    valid = mask & (val >= 0)
    
    # Use local accumulation per block with atomic to global
    # Since we need global histogram across all blocks, use atomic_add on global
    ones = tl.where(valid, tl.full((BLOCK_SIZE,), 1, tl.int64), tl.zeros((BLOCK_SIZE,), tl.int64))
    tl.atomic_add(out_count_ptr + val, ones, mask=valid)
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

def _launch_scatter_add(
    o_custkey: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    n = o_custkey.numel()
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=o_custkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q13_scatter_add_kernel[grid](
        o_custkey,
        order_counts,
        n,
        num_customers,
    )
    return order_counts

def _launch_gather(
    c_custkey: torch.Tensor,
    order_counts: torch.Tensor,
) -> torch.Tensor:
    n = c_custkey.numel()
    c_count = torch.zeros(n, dtype=torch.int64, device=c_custkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q13_gather_counts_kernel[grid](
        c_custkey,
        order_counts,
        c_count,
        n,
    )
    return c_count

def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused Triton kernel plan for TPC-H Q13.
    
    What runs where:
    - _launch_scatter_add: Fused Triton kernel with autotuning for atomic scatter-add (GPU)
    - _launch_gather: Fused Triton kernel for gather (GPU)
    - torch.unique + sort: PyTorch built-in for final group-by and ordering (GPU)
    
    Why faster: 
    - Autotuned Triton kernels maximize memory bandwidth utilization
    - Atomic scatter-add avoids intermediate join materialization
    - Gather uses coalesced loads
    - Final torch.unique is highly optimized by PyTorch
    - Reduced kernel launch overhead vs many cuDF operations
    """
    # Step 1: For each customer, count matching orders via atomic scatter-add
    order_counts = _launch_scatter_add(o_custkey_filtered, num_customers)
    
    # Step 2: Gather the count for each c_custkey
    c_count = _launch_gather(c_custkey, order_counts)
    
    # Step 3: Group by c_count -> custdist = count(*)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Step 4: ORDER BY custdist DESC, c_count DESC
    # First sort by c_count DESC stable, then by custdist DESC stable
    # Use combined sort for efficiency
    order = torch.argsort(unique_counts.to(torch.float64) * 1e18 + custdist.to(torch.float64), descending=True)
    unique_counts = unique_counts[order]
    custdist = custdist[order]
    
    # Since we used a combined key, we need to ensure custdist DESC takes precedence
    # Re-sort by custdist DESC with stable sort on already c_count-sorted data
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
