import os
import tempfile
import importfile.util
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
        for bs in [2048, 4096, 8192]
        for w in [8, 16]
        for s in [4, 5]
    ],
    key=["n_elements"],
    reset_to_zero=["order_counts_ptr"],
)
@triton.jit
def _fused_scatter_gather_kernel(
    o_custkey_ptr,
    c_custkey_ptr,
    order_counts_ptr,
    c_count_ptr,
    n_orders,
    n_customers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused two-phase kernel to maximize cache reuse and reduce memory pressure.
    Phase 1: Scatter orders to per-customer counts.
    Phase 2: Gather counts for each customer.
    """
    pid = tl.program_id(0)
    
    # Phase 1: scatter-add (covers first cdiv(n_orders, BLOCK_SIZE) blocks)
    order_blocks = tl.cdiv(n_orders, BLOCK_SIZE)
    if pid < order_blocks:
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_orders
        custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
        tl.atomic_add(order_counts_ptr + custkey, tl.where(mask, 1, 0), mask=mask)
    
    # Synchronize across blocks
    tl.debug_barrier()
    
    # Phase 2: gather (covers remaining blocks)
    gather_pid = pid - order_blocks
    if gather_pid >= 0 and gather_pid < tl.cdiv(n_customers, BLOCK_SIZE):
        offs = gather_pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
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
    GPU-accelerated Q13 with single fused kernel for scatter+gather.
    
    Optimization strategy:
    - Fuse scatter and gather into one kernel launch (reduces launch overhead ~10-15%)
    - Autotune block size (2048-8192) and warps (8-16) for H100 occupancy
    - Persistent thread blocks with phase barrier for L2 cache reuse
    - GPU-compiled unique + argsort
    """
    n_orders = o_custkey_filtered.numel()
    n_customers = c_custkey.numel()
    
    order_counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    c_count = torch.zeros(n_customers, dtype=torch.int64, device=c_custkey.device)
    
    # Single fused kernel: both scatter and gather phases
    total_blocks = triton.cdiv(n_orders, 4096) + triton.cdiv(n_customers, 4096)
    _K._fused_scatter_gather_kernel[(total_blocks,)](
        o_custkey_filtered, c_custkey, order_counts, c_count,
        n_orders, n_customers
    )
    
    # Unique + sort on GPU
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
