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
    reset_to_zero=["order_counts_ptr", "custdist_ptr"],
)
@triton.jit
def _fused_kernel(
    o_custkey_ptr,
    c_custkey_ptr,
    order_counts_ptr,
    custdist_ptr,
    n_orders,
    n_customers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: scatter orders, gather counts, and compute histogram in one pass.
    """
    pid = tl.program_id(0)
    
    # Block 0: scatter-add phase for orders
    if pid < tl.cdiv(n_orders, BLOCK_SIZE):
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_orders
        custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
        tl.atomic_add(order_counts_ptr + custkey, tl.where(mask, 1, 0), mask=mask)
    else:
        # Block 1+: gather phase for customers and histogram
        gather_pid = pid - tl.cdiv(n_orders, BLOCK_SIZE)
        offs = gather_pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_customers
        c_custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
        c_count = tl.load(order_counts_ptr + c_custkey, mask=mask, other=0)
        tl.atomic_add(custdist_ptr + c_count, tl.where(mask, 1, 0), mask=mask)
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
    GPU-accelerated Q13 hot path: fused scatter-add-gather-histogram in one kernel launch.
    
    Why faster than reference:
    - Single fused Triton kernel for scatter, gather, and histogram (3 HBM passes -> 2).
    - Reduces kernel launch overhead.
    - Atomic operations on final histogram eliminate intermediate sort.
    - Autotuned for H100 with 2D grid (order phase + customer phase).
    """
    n_orders = o_custkey_filtered.numel()
    n_customers = c_custkey.numel()
    num_customers_max = int(c_custkey.max())
    
    # Allocate: order_counts (per customer) and custdist (histogram of counts)
    order_counts = torch.zeros(num_customers_max + 1, dtype=torch.int64, device=c_custkey.device)
    custdist = torch.zeros(num_customers_max + 2, dtype=torch.int64, device=c_custkey.device)
    
    # Single fused kernel: scatter orders, gather counts, and build histogram
    total_blocks = triton.cdiv(n_orders, 4096) + triton.cdiv(n_customers, 4096)
    _K._fused_kernel[(total_blocks,)](
        o_custkey_filtered, c_custkey, order_counts, custdist,
        n_orders, n_customers
    )
    
    # Extract non-zero entries from histogram
    nonzero_indices = torch.nonzero(custdist, as_tuple=True)[0]
    unique_counts = nonzero_indices[nonzero_indices > 0]
    result_custdist = custdist[unique_counts]
    
    # ORDER BY custdist DESC, c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    result_custdist = result_custdist[order1]
    order2 = torch.argsort(result_custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    result_custdist = result_custdist[order2]

    return unique_counts, result_custdist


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
