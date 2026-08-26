import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk so @triton.jit has a real file path.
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
)
@triton.jit
def _scatter_count_kernel(
    o_custkey_ptr,        # int64 pointer: filtered order custkeys
    counts_ptr,           # int64 pointer: output histogram (size = num_customers+1)
    n_elements,           # int: number of filtered orders
    num_customers,        # int: max custkey value (histogram size - 1)
    BLOCK_SIZE: tl.constexpr,
):
    """
    One pass over filtered order custkeys; atomically increment the per-customer
    counter.  Memory-bound: each element touches counts_ptr once via atomic_add.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    # Only write valid & in-range entries
    valid = mask & (custkey >= 0) & (custkey <= num_customers)
    # scatter atomic increment
    tl.atomic_add(counts_ptr + custkey, tl.where(valid, 1, 0).to(tl.int64), mask=valid)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _gather_c_count_kernel(
    c_custkey_ptr,        # int64 pointer: customer custkeys
    counts_ptr,           # int64 pointer: histogram (size = num_customers+1)
    c_count_out_ptr,      # int64 pointer: output per-customer order count
    n_elements,           # int: number of customers
    num_customers,        # int: max custkey
    BLOCK_SIZE: tl.constexpr,
):
    """
    Gather per-customer order count from the histogram.
    One pass over customers.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    # Clamp to valid range for safe load
    safe_key = tl.where(mask & (custkey >= 0) & (custkey <= num_customers), custkey, 0)
    cnt = tl.load(counts_ptr + safe_key, mask=mask, other=0)
    cnt = tl.where(mask, cnt, 0)
    tl.store(c_count_out_ptr + offs, cnt, mask=mask)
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


# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------

def _launch_scatter_count(
    o_custkey_t: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    """
    Build a histogram: counts[custkey] = number of filtered orders for that customer.
    Uses atomic_add via Triton – one fused pass, memory-bound.
    """
    counts = torch.zeros(num_customers + 1, dtype=torch.int64, device=o_custkey_t.device)
    n = o_custkey_t.numel()
    if n > 0:
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._scatter_count_kernel[grid](
            o_custkey_t,
            counts,
            n,
            num_customers,
        )
    return counts


def _launch_gather_c_count(
    c_custkey_t: torch.Tensor,
    counts: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    """
    Gather per-customer order count from histogram.
    One pass over customers – memory-bound, fused Triton kernel.
    """
    n = c_custkey_t.numel()
    c_count = torch.empty(n, dtype=torch.int64, device=c_custkey_t.device)
    if n > 0:
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._gather_c_count_kernel[grid](
            c_custkey_t,
            counts,
            c_count,
            n,
            num_customers,
        )
    return c_count


# ---------------------------------------------------------------------------
# Core compute
# ---------------------------------------------------------------------------

def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    What runs where:
    - Two Triton fused kernels on GPU:
      1. _scatter_count_kernel: one pass over filtered orders, atomic histogram.
      2. _gather_c_count_kernel: one pass over customers, gather from histogram.
    - torch.unique + two argsort for final GROUP BY / ORDER BY (small output).

    Why faster than reference:
    - Reference uses scatter_add_ (good) but also allocates `ones` tensor.
      Here we avoid the ones tensor and do the scatter atomically in Triton.
    - The gather step is also fused, avoiding an extra indexing op.
    - For the final sort/unique step the output is small (bounded by distinct
      order-count values), so eager PyTorch is fine.

    Memory-bound analysis:
    - scatter: reads O(|filtered_orders|) int64 keys, writes via atomic to
      histogram of size O(num_customers) – one HBM pass each direction.
    - gather: reads O(|customers|) keys + histogram entries, writes c_count.
    - Both fit the memory-bound profile; Triton fusion removes extra temporaries.
    """
    # Step 1: build per-customer order count histogram via fused Triton scatter
    counts = _launch_scatter_count(
        o_custkey_filtered.to(torch.int64),
        num_customers,
    )

    # Step 2: gather c_count for each customer (LEFT OUTER JOIN: 0 for no orders)
    c_count = _launch_gather_c_count(
        c_custkey.to(torch.int64),
        counts,
        num_customers,
    )

    # Step 3: GROUP BY c_count -> custdist (small result; eager is fine)
    unique_counts, custdist = torch.unique(c_count, return_counts=True)

    # Step 4: ORDER BY custdist DESC, c_count DESC
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]

    return unique_counts, custdist


# ---------------------------------------------------------------------------
# Public entry point – verbatim from reference
# ---------------------------------------------------------------------------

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
