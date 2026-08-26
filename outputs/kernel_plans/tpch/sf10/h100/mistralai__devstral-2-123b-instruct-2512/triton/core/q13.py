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

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_customers", "n_orders"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _q13_cnt_kernel(
    orderkey_ptr,  # o_custkey filtered
    counts_ptr,    # output: per-customer order counts
    n_customers,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    # Load orders and atomically count per customer
    ok = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    keep = mask & (ok > 0) & (ok <= n_customers)
    # Replace loop with vectorized operations
    tl.atomic_add(counts_ptr + ok, tl.where(keep, 1, 0))

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_customers"],
    reset_to_zero=["custdist_ptr"],
)
@triton.jit
def _q13_hist_kernel(
    custkey_ptr,
    counts_ptr,
    custdist_ptr,  # output counts for each group
    n_customers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers

    # Load custkey and gather counts
    ck = tl.load(custkey_ptr + offs, mask=mask, other=0)
    cnt = tl.load(counts_ptr + ck, mask=mask, other=0)

    # Atomic-add to group histograms
    tl.atomic_add(custdist_ptr + cnt, tl.where(mask, 1, 0))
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
    Memory-bound Triton hot path:
      - Count orders per customer with atomic_add
      - Build histogram over counts with atomic_add
      - Fewer kernel launches and memory traffic
    """
    n_orders = o_custkey_filtered.numel()
    n_cust = c_custkey.numel()

    # 1) count orders per customer
    counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._q13_cnt_kernel[grid](o_custkey_filtered, counts, num_customers, n_orders)

    # 2) gather counts for each customer
    c_count = counts[c_custkey.to(torch.int64)]

    # 3) group counts over all customers
    custdist = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    grid = lambda meta: (triton.cdiv(n_cust, meta["BLOCK_SIZE"]),)
    _K._q13_hist_kernel[grid](c_custkey, counts, custdist, n_cust)

    # 4) unique counts and their population
    unique_counts = torch.arange(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    valid = custdist > 0
    unique_counts = unique_counts[valid]
    custdist = custdist[valid]

    # 5) ORDER BY custdist DESC, c_count DESC
    order = torch.lexsort((-unique_counts, -custdist))
    unique_counts = unique_counts[order]
    custdist = custdist[order]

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
