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
    key=["n_elements"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _scatter_count_kernel(
    custkey_ptr, counts_ptr, n_elements,
    num_buckets,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    ck = tl.load(custkey_ptr + offs, mask=mask, other=0)
    # ck is in [1, num_buckets]; safe since mask guards lanes
    valid = mask & (ck >= 0) & (ck < num_buckets)
    tl.atomic_add(counts_ptr + ck, 1, mask=valid)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_customers"],
    reset_to_zero=["hist_ptr"],
)
@triton.jit
def _gather_hist_kernel(
    custkey_ptr, counts_ptr, hist_ptr,
    n_customers, max_count,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    ck = tl.load(custkey_ptr + offs, mask=mask, other=0)
    cnt = tl.load(counts_ptr + ck, mask=mask, other=0)
    valid = mask & (cnt >= 0) & (cnt <= max_count)
    tl.atomic_add(hist_ptr + cnt, 1, mask=valid)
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
    GPU hot path:
      1) Triton scatter-add: count orders per custkey into counts[0..num_customers].
      2) Triton gather + histogram: for each c_custkey, load count, atomic_add into hist[c_count].
      3) Small CPU/GPU sort over histogram (compact) for final ORDER BY.
    Both passes are memory-bound; we replace the eager scatter_add + unique by two fused
    Triton passes that touch each row exactly once and produce a tiny histogram.
    """
    device = c_custkey.device
    n_buckets = num_customers + 1

    # Pass 1: count orders per customer (filtered orders)
    counts = torch.zeros(n_buckets, dtype=torch.int64, device=device)
    n_orders = o_custkey_filtered.numel()
    if n_orders > 0:
        grid1 = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
        _K._scatter_count_kernel[grid1](
            o_custkey_filtered, counts, n_orders, n_buckets,
        )

    # Pass 2: histogram of counts over c_custkey list
    # Max possible orders per customer is bounded by n_orders, but practically small.
    # Use n_orders + 1 as a safe upper bound; the histogram array is tiny vs n_orders.
    n_cust = c_custkey.numel()
    max_count = int(counts.max().item()) if n_buckets > 0 else 0
    hist = torch.zeros(max_count + 1, dtype=torch.int64, device=device)
    if n_cust > 0:
        grid2 = lambda meta: (triton.cdiv(n_cust, meta["BLOCK_SIZE"]),)
        _K._gather_hist_kernel[grid2](
            c_custkey, counts, hist, n_cust, max_count,
        )

    # Filter out zero-custdist entries (unique counts only)
    nonzero_mask = hist > 0
    unique_counts = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(-1).to(torch.int64)
    custdist = hist[unique_counts]

    # ORDER BY custdist DESC, c_count DESC (stable: sort by c_count desc first, then custdist desc)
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

    Description:
      - cuDF: regex filter on o_comment (string ops stay in libcudf).
      - Triton (GPU hot path): two fused passes over int64 keys.
          Pass 1: scatter atomic-add to build per-customer order counts.
          Pass 2: gather count for each c_custkey + atomic-add into a small histogram
                  indexed by c_count. This avoids a full torch.unique() over 1.5M rows.
      - Small final sort (histogram is tiny) for ORDER BY.
      Memory-bound rationale: each input row is read once; only tiny histogram traffic
      hits HBM at scatter time. Replaces the eager scatter_add + unique pipeline.

    Params:
        comment_pattern (str): SQL LIKE pattern to NOT match (default '%special%requests%').
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # cuDF: NOT LIKE '%special%requests%'  -> regex .*special.*requests.*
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
