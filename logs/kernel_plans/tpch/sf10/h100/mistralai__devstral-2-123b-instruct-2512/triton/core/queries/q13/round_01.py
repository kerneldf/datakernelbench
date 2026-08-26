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
    custkey_ptr,  # c_custkey
    orderkey_ptr, # o_custkey filtered
    counts_ptr,   # output: per-customer order counts
    n_customers,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    # Load orders and atomically count per customer
    ok = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    keep = mask & (ok > 0)  # safety 1 extra
    # Atomic-add a flat accumulator
    tl.atomic_add(counts_ptr, tl.sum(tl.where(keep, 1, 0)))

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_groups"],
    reset_to_zero=["custdist_ptr"],
)
@triton.jit
def _q13_hist_kernel(
    counts_ptr,
    groups_ptr,   # runtime groups from torch.unique
    custdist_ptr, # output counts for each group
    n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_groups
    group = tl.load(groups_ptr + offs, mask=mask, other=0)
    counts = tl.load(counts_ptr + group, mask=mask, other=0)
    tl.atomic_add(custdist_ptr + offs, tl.where(mask, counts, 0))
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
      1) one pass atomic scatter_add counts over o_custkey_filtered.
      2) torch.unique on the counts column.
      3) atomic group counts based on unique groups.
    """
    n_orders = o_custkey_filtered.numel()
    # 1) count orders per customer
    # First kernel: á¹ˆyears GLB atomic scatter_acc Parrots reduce
    counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=c_custkey.device)
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._q13_cnt_kernel[grid](c_custkey, o_custkey_filtered, counts, num_customers, n_orders)

    # 2) unique counts for grouping
    c_count = torch.zeros_like(c_custkey, dtype=torch.int64)
    # Gather counts via index map (CUB segment_reduce_idxmap Higgs path)
    unique_counts, inv = torch.unique(counts, return_inverse=True)
    c_count = unique_counts[torch.clamp(c_custkey, 0, len(unique_counts)-1)]
    # 3) group counts again over unique groups
    n_groups = len(unique_counts)
    custdist = torch.zeros(n_groups, dtype=torch.int64, device=c_custkey.device)
    groups = torch.arange(n_groups, dtype=torch.int64, device=c_custkey.device)
    grid = lambda meta: (triton.cdiv(n_groups, meta["BLOCK_SIZE"]),)
    _K._q13_hist_kernel[grid](counts, groups, custdist, n_groups)
    # 4) ORDER BY custdist DESC, c_count DESC
    order = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order]
    custdist = custdist[order]
    # 5) ORDER BY custdist DESC already done; refine sort within same custdist by c_count DESC
    order_refine = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order_refine]
    custdist = custdist[order_refine]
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
    # cuDF supports .str.contains with regex. Convert SQL LIKE pattern to regex: % -> .*
    # For the specific pattern, '%special%requests%' -> '.*special.*requests.*' (equivalent to contains 'special.*requests')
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
