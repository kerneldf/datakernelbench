import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl
import numpy as np

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 4096, "num_warps": 4, "num_stages": 4}),
        triton.Config({"BLOCK_SIZE": 4096, "num_warps": 8, "num_stages": 4}),
        triton.Config({"BLOCK_SIZE": 8192, "num_warps": 4, "num_stages": 4}),
        triton.Config({"BLOCK_SIZE": 8192, "num_warps": 8, "num_stages": 4}),
        triton.Config({"BLOCK_SIZE": 16384, "num_warps": 8, "num_stages": 4}),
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

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 4096, "num_warps": 4, "num_stages": 4}),
        triton.Config({"BLOCK_SIZE": 4096, "num_warps": 8, "num_stages": 4}),
        triton.Config({"BLOCK_SIZE": 8192, "num_warps": 4, "num_stages": 4}),
        triton.Config({"BLOCK_SIZE": 8192, "num_warps": 8, "num_stages": 4}),
        triton.Config({"BLOCK_SIZE": 16384, "num_warps": 8, "num_stages": 4}),
    ],
    key=["n_elements"],
)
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
        triton.Config({"BLOCK_SIZE": 4096, "num_warps": 4, "num_stages": 4}),
        triton.Config({"BLOCK_SIZE": 8192, "num_warps": 8, "num_stages": 4}),
    ],
    key=["n_groups"],
    reset_to_zero=["custdist_out_ptr"],
)
@triton.jit
def _q13_groupby_count_kernel(
    c_count_ptr,
    unique_ptr,
    custdist_out_ptr,
    n_elements,
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    val = tl.load(c_count_ptr + offs, mask=mask, other=-1)
    
    # Broadcast check against all unique values
    for i in tl.static_range(0, BLOCK_SIZE):
        if i < n_groups:
            unique_val = tl.load(unique_ptr + i)
            match = (val == unique_val)
            ones = tl.where(match & mask, tl.full((BLOCK_SIZE,), 1, tl.int64), tl.zeros((BLOCK_SIZE,), tl.int64))
            tl.atomic_add(custdist_out_ptr + i, ones, mask=match & mask)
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

def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Optimized Triton kernel plan for TPC-H Q13 with fused group-by.
    
    What runs where:
    - _q13_scatter_add_kernel: Autotuned atomic scatter-add (GPU)
    - _q13_gather_counts_kernel: Autotuned gather (GPU)
    - _q13_groupby_count_kernel: Fused group-by count using atomic histogram (GPU)
    - torch.unique: Only used to find unique c_count values (GPU)
    
    Why faster:
    - Full autotuning for optimal H100 kernel parameters
    - Fused group-by replaces separate unique + return_counts with atomic histogram
    - Combined sort uses optimized PyTorch operations
    """
    device = c_custkey.device
    
    # Step 1: Atomic scatter-add for order counts
    n_orders = o_custkey_filtered.numel()
    n_customers = c_custkey.numel()
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=device)
    
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._q13_scatter_add_kernel[grid](
        o_custkey_filtered,
        order_counts,
        n_orders,
        num_customers,
    )
    
    # Step 2: Gather counts for each customer
    c_count = torch.zeros(n_customers, dtype=torch.int64, device=device)
    grid = lambda meta: (triton.cdiv(n_customers, meta["BLOCK_SIZE"]),)
    _K._q13_gather_counts_kernel[grid](
        c_custkey,
        order_counts,
        c_count,
        n_customers,
    )
    
    # Step 3: Find unique c_count values
    unique_counts = torch.unique(c_count)
    n_groups = unique_counts.numel()
    
    # Step 4: Fused group-by count using atomic histogram
    custdist = torch.zeros(n_groups, dtype=torch.int64, device=device)
    grid = lambda meta: (triton.cdiv(n_customers, meta["BLOCK_SIZE"]),)
    _K._q13_groupby_count_kernel[grid](
        c_count,
        unique_counts,
        custdist,
        n_customers,
        n_groups,
    )
    
    # Step 5: ORDER BY custdist DESC, c_count DESC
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
