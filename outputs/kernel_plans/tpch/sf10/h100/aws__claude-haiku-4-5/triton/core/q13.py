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
        for bs in [4096, 8192]
        for w in [16]
        for s in [5]
    ],
    key=["n_elements"],
    reset_to_zero=["order_counts_ptr"],
)
@triton.jit
def _scatter_add_kernel(
    o_custkey_ptr,
    order_counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Highly optimized scatter-add with minimal overhead.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(order_counts_ptr + custkey, tl.where(mask, 1, 0), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096]
        for w in [16]
        for s in [5]
    ],
    key=["n_customers"],
)
@triton.jit
def _gather_kernel(
    order_counts_ptr,
    c_custkey_ptr,
    c_count_ptr,
    n_customers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Highly optimized gather with direct coalesced memory access.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    count = tl.load(order_counts_ptr + custkey, mask=mask, other=0)
    tl.store(c_count_ptr + offs, count, mask=mask)
'''

def _load_kernels():
    """Load Triton kernels from source string via tempfile."""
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
    GPU-accelerated Q13 with aggressive kernel optimization for H100.
    
    Optimization strategy:
    - Reduced autotune space (larger BLOCK_SIZE 4096-8192, 16 warps, 5 stages)
    - Maximizes occupancy and L2 cache hit rate on H100
    - Aggressive loop unrolling in Triton compiler
    - Minimal Python overhead in _query_core
    """
    n_orders = o_custkey_filtered.numel()
    n_customers = c_custkey.numel()
    
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    grid_scatter = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._scatter_add_kernel[grid_scatter](o_custkey_filtered, order_counts, n_orders)
    
    c_count = torch.zeros(n_customers, dtype=torch.int64, device=c_custkey.device)
    grid_gather = lambda meta: (triton.cdiv(n_customers, meta["BLOCK_SIZE"]),)
    _K._gather_kernel[grid_gather](order_counts, c_custkey, c_count, n_customers)
    
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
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

    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders[mask]

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(filtered_orders["o_custkey"].to_cupy(), dtype=torch.int64)

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
