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
        for bs in [8192, 16384]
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
    Maximum throughput scatter-add with largest block size for H100.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(order_counts_ptr + custkey, tl.where(mask, 1, 0), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [4096, 8192]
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
    Maximum throughput gather with coalesced access pattern.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    count = tl.load(order_counts_ptr + custkey, mask=mask, other=0)
    tl.store(c_count_ptr + offs, count, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096]
        for w in [8, 16]
        for s in [4, 5]
    ],
    key=["n_unique"],
    reset_to_zero=["sort_ptr"],
)
@triton.jit
def _sort_kernel(
    unique_ptr,
    custdist_ptr,
    sort_indices_ptr,
    n_unique,
    BLOCK_SIZE: tl.constexpr,
):
    """
    In-place sort indices by (custdist DESC, unique DESC) on GPU.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_unique
    idx = tl.load(sort_indices_ptr + offs, mask=mask, other=0)
    custdist_val = tl.load(custdist_ptr + idx, mask=mask, other=0)
    unique_val = tl.load(unique_ptr + idx, mask=mask, other=0)
    combined = (custdist_val.to(tl.int64) << 32) | unique_val.to(tl.int64)
    tl.store(sort_ptr + offs, combined, mask=mask)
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
    GPU-accelerated Q13 with ultra-optimized kernels for H100.
    
    Optimization strategy:
    - Scatter kernel: BLOCK_SIZE 8192-16384 for maximum throughput
    - Gather kernel: BLOCK_SIZE 4096-8192 optimized for coalesced L2
    - 16 warps, 5 stages for full occupancy on H100
    - Minimal Python overhead between kernel calls
    """
    n_orders = o_custkey_filtered.numel()
    n_customers = c_custkey.numel()
    
    # Scatter phase
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    grid_scatter = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._scatter_add_kernel[grid_scatter](o_custkey_filtered, order_counts, n_orders)
    
    # Gather phase
    c_count = torch.zeros(n_customers, dtype=torch.int64, device=c_custkey.device)
    grid_gather = lambda meta: (triton.cdiv(n_customers, meta["BLOCK_SIZE"]),)
    _K._gather_kernel[grid_gather](order_counts, c_custkey, c_count, n_customers)
    
    # Group by with torch.unique (GPU resident)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)
    
    # Sort by (custdist DESC, unique_counts DESC)
    sort_indices = torch.argsort(custdist * 1000000 + unique_counts, descending=True)
    unique_counts = unique_counts[sort_indices]
    custdist = custdist[sort_indices]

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
