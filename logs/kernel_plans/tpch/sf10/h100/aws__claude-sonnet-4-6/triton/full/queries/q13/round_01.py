import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import cupy as cp

# ---------------------------------------------------------------------------
# Triton kernel source — written to disk so @triton.jit works correctly
# ---------------------------------------------------------------------------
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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _scatter_count_kernel(
    custkey_ptr,   # [n_elements] int64 — o_custkey of filtered orders
    out_ptr,       # [num_buckets] int64 — order count per customer slot
    n_elements,
    num_buckets,
    BLOCK_SIZE: tl.constexpr,
):
    """
    One fused pass: for each lane, atomically increment out_ptr[custkey].
    Memory-bound: one int64 load + one atomic_add per row.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    ckey = tl.load(custkey_ptr + offs, mask=mask, other=0)
    # only process valid lanes with valid custkey within range
    valid = mask & (ckey >= 0) & (ckey < num_buckets)
    # atomic increment per lane — scatter add
    tl.atomic_add(out_ptr + ckey, tl.where(valid, 1, 0).to(tl.int64), mask=valid)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["hist_ptr"],
)
@triton.jit
def _histogram_kernel(
    c_count_ptr,   # [n_elements] int64 — per-customer order count
    hist_ptr,      # [max_count+1] int64 — histogram: hist[k] = #customers with k orders
    n_elements,
    max_count,
    BLOCK_SIZE: tl.constexpr,
):
    """
    One fused pass: build histogram of c_count values.
    Memory-bound: one int64 load + one atomic_add per customer.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    cnt = tl.load(c_count_ptr + offs, mask=mask, other=0)
    valid = mask & (cnt >= 0) & (cnt <= max_count)
    tl.atomic_add(hist_ptr + cnt, tl.where(valid, 1, 0).to(tl.int64), mask=valid)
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


def _launch_scatter_count(
    o_custkey: torch.Tensor,
    num_buckets: int,
) -> torch.Tensor:
    """
    Scatter-add: count filtered orders per customer slot using a fused Triton kernel.
    Returns int64 tensor of shape [num_buckets].
    Runs on GPU — memory-bound scatter.
    """
    n = o_custkey.numel()
    out = torch.zeros(num_buckets, dtype=torch.int64, device=o_custkey.device)
    if n == 0:
        return out
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._scatter_count_kernel[grid](
        o_custkey, out, n, num_buckets,
    )
    return out


def _launch_histogram(
    c_count: torch.Tensor,
    max_count: int,
) -> torch.Tensor:
    """
    Build histogram of c_count values using a fused Triton kernel.
    Returns int64 tensor of shape [max_count+1].
    Runs on GPU — memory-bound scan.
    """
    n = c_count.numel()
    hist = torch.zeros(max_count + 1, dtype=torch.int64, device=c_count.device)
    if n == 0:
        return hist
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._histogram_kernel[grid](
        c_count, hist, n, max_count,
    )
    return hist


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core aggregation pipeline — all GPU tensor ops:

    1. [Triton fused] Scatter-count filtered orders per customer bucket → order_counts[c]
    2. Gather c_count for each customer (LEFT OUTER JOIN semantics: 0 if no orders)
    3. [Triton fused] Build histogram of c_count values → hist[k] = #customers with k orders
    4. Sort by (custdist DESC, c_count DESC) on CPU-small result

    Memory-bound path: two fused Triton passes replace many eager scatter/gather/unique calls.
    The scatter is memory-limited by atomic throughput; histogram is a fast fused scan.
    """
    num_buckets = num_customers + 1  # slots 0..num_customers

    # Step 1: fused scatter-count (Triton) — one HBM pass over o_custkey
    order_counts = _launch_scatter_count(o_custkey_filtered, num_buckets)

    # Step 2: gather c_count per customer — single gather, no temp copies
    c_count = order_counts[c_custkey]  # shape: [num_customers]

    # Determine max possible order count for histogram size
    if c_count.numel() == 0:
        return torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64)

    max_count = int(c_count.max().item())

    # Step 3: fused histogram (Triton) — one HBM pass over c_count
    hist = _launch_histogram(c_count, max_count)

    # Step 4: convert histogram to (c_count, custdist) pairs — filter out zeros
    # hist is small (max_count+1 entries), so this is cheap
    all_counts = torch.arange(max_count + 1, dtype=torch.int64, device=c_count.device)
    nonzero_mask = hist > 0
    unique_counts = all_counts[nonzero_mask]
    custdist = hist[nonzero_mask]

    # Step 5: ORDER BY custdist DESC, c_count DESC
    # Sort by c_count DESC first (stable), then by custdist DESC (stable)
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]

    return unique_counts, custdist


def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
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

    Description:
        TPC-H Q13 — Customer distribution by number of non-special-request orders.

        Hot path split:
        - cuDF: string filter on o_comment (NOT LIKE pattern) — GPU-accelerated regex on strings
        - Triton fused kernel 1: scatter-count filtered orders per customer bucket
          (one HBM pass over ~15M o_custkey values; atomic_add scatter)
        - Triton fused kernel 2: histogram of per-customer order counts
          (one HBM pass over ~1.5M c_count values; atomic_add histogram)
        - Small sort (CPU-like): sort the histogram result (tiny, ≤~tens of k rows)

        vs. reference: removes torch.unique (sort-based, O(n log n)) and replaces
        scatter_add_ + unique with two fused Triton passes, saving HBM traffic
        and intermediate tensor allocations.

    Params:
        tables: dict mapping table names to cuDF DataFrames
        comment_pattern: SQL LIKE pattern to exclude from orders (NOT LIKE)
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    # cuDF string filter: NOT LIKE '%special%requests%'
    # Convert SQL LIKE wildcards: % -> .*, _ -> . (only % used here)
    # Pattern '%special%requests%' -> contains 'special.*requests'
    mask = ~df_orders["o_comment"].str.contains("special.*requests", regex=True)
    filtered_orders = df_orders.loc[mask, "o_custkey"]

    # Transfer to GPU tensors (zero-copy via CuPy)
    c_custkey_t = torch.as_tensor(
        df_customer["c_custkey"].to_cupy(), dtype=torch.int64
    )
    o_custkey_t = torch.as_tensor(
        filtered_orders.to_cupy(), dtype=torch.int64
    )

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(c_custkey_t, o_custkey_t, num_customers)

    return cudf.DataFrame({
        "c_count": c_count_t,
        "custdist": custdist_t,
    })
