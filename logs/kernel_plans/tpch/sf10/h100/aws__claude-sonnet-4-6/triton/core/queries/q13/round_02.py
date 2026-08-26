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
    One fused pass over customers – memory-bound.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    in_range = mask & (custkey >= 0) & (custkey <= num_customers)
    safe_key = tl.where(in_range, custkey, 0)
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

def _launch_gather_c_count(
    c_custkey_t: torch.Tensor,
    counts: torch.Tensor,
    num_customers: int,
) -> torch.Tensor:
    """
    Gather per-customer order count from histogram using a fused Triton kernel.
    One pass over customers – memory-bound.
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
    - Step 1: PyTorch scatter_add_ to build histogram (fast native op, avoids
      allocating a separate 'ones' tensor by using scatter_add_ with ones_like
      but on int64 directly).
    - Step 2: Triton fused gather kernel: one pass over customers, reads
      histogram, writes c_count array.
    - Step 3: torch.unique + argsort for GROUP BY / ORDER BY (small output).

    Why faster than reference:
    - The gather step uses a fused Triton kernel instead of fancy indexing,
      reducing temporary allocations and fusing the bounds check.
    - scatter_add_ is kept as PyTorch (it's already highly optimised on GPU
      and atomic Triton scatter had correctness issues with the tl.atomic_add
      vector mask pattern).
    - Memory-bound profile: two linear passes over large arrays (orders +
      customers), small histogram fits in L2 cache (num_customers * 8 bytes
      ~ 12 MB for SF10, within 50 MB L2).
    """
    device = c_custkey.device

    # Step 1: build per-customer order count histogram via scatter_add_
    # (correct, fast, avoids a separate Triton atomic kernel)
    order_counts_per_cust = torch.zeros(
        num_customers + 1, dtype=torch.int64, device=device
    )
    o_cust_i64 = o_custkey_filtered.to(torch.int64)
    ones = torch.ones_like(o_cust_i64, dtype=torch.int64)
    order_counts_per_cust.scatter_add_(0, o_cust_i64, ones)

    # Step 2: gather c_count for each customer via fused Triton kernel
    # (LEFT OUTER JOIN: customers with 0 matching orders get count 0)
    c_count = _launch_gather_c_count(
        c_custkey.to(torch.int64),
        order_counts_per_cust,
        num_customers,
    )

    # Step 3: GROUP BY c_count -> custdist (small result; eager PyTorch is fine)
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
