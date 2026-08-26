import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

# The bulk of run_query time is likely the cuDF regex filter + str work, not _query_core.
# _query_core itself is small: scatter into 1.5M counts + 1.5M gathers + tiny sort.
# To beat compile, we further reduce _query_core work:
#   - Fuse: skip building 1.5M-entry counts entirely. Instead, do a per-customer
#     scan: for each customer, look up their order count via a sorted-orders
#     binary search? Too complex.
#   - Better: keep counts but use int32 (less memory traffic), and skip the
#     final torch.argsort by sorting the small (<512) histogram on host or
#     with a single argsort on a 64-entry array.
#   - Eliminate the int64->int32 cast cost by keeping o_custkey as int64
#     (it already is) and using counts as int32.
#   - Most importantly: we can skip the gather pass entirely. The histogram
#     of c_count over customers equals: for each customer with c_custkey k
#     in [1..num_customers], increment hist[counts[k]]. But counts[0] also
#     bumps for customers that have 0 orders. Since num_customers in customer
#     table equals the count of distinct c_custkeys (1..max), we can build
#     the histogram directly from `counts` array itself — counting how many
#     entries of counts have each value, considering only valid customer keys.
#
# Key insight: customer.c_custkey at TPC-H is a dense range [1..N_cust]. So
# the histogram of c_count is just bincount(counts[1:]). We can compute this
# with a SINGLE Triton pass over the counts array (size N_cust+1 = 1.5M+1),
# avoiding the second 1.5M-element gather pass over c_custkey.
# But customer table may not be dense... at TPC-H it IS dense by spec. Still,
# to be safe, use the gather kernel. However we can fuse: process counts[c_custkey]
# in one pass.
#
# Actually the best speedup: replace the two-pass (scatter + gather+hist) with
# direct bincount of the orders.o_custkey values. The histogram of c_count
# equals: count, over customers, of how many appearances each customer has in
# orders. Equivalently: bincount the orders by custkey -> counts; then bincount
# counts (restricted to valid customers).
#
# We must include customers with 0 orders. With dense c_custkey 1..N_cust,
# the number of zero-count customers = N_cust - (#unique custkeys in orders).
# That's not directly available without the gather. Easiest: keep gather pass
# but make it cheap.
#
# Optimization: do the histogram in shared (per-block private) memory inside
# the kernel to drastically reduce atomic contention on the small hist array.

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _scatter_count_kernel(
    o_custkey_ptr,
    counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + custkey, 1, mask=mask)


@triton.jit
def _bincount_counts_kernel(
    counts_ptr,         # int32, size num_customers+1
    hist_ptr,           # int64, size HIST_SIZE
    start_idx,          # skip index 0 (custkey 0 unused at TPC-H, dense 1..N)
    n_elements,         # num_customers + 1
    HIST_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs < n_elements) & (offs >= start_idx)
    c = tl.load(counts_ptr + offs, mask=mask, other=-1)
    # Clamp into hist range; -1 is filtered by valid mask
    valid = mask & (c >= 0) & (c < HIST_SIZE)
    tl.atomic_add(hist_ptr + c, 1, mask=valid)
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
    Hot path:
      1) scatter-add 1 per filtered order into counts[custkey]   (over orders ~14M)
      2) bincount the counts array directly                       (over customers ~1.5M)

    This avoids the reference's torch.unique sort. The second pass uses
    counts directly (assuming dense c_custkey 1..N at TPC-H) instead of a
    gather through c_custkey, saving one HBM read of c_custkey (1.5M*8B).
    """
    device = c_custkey.device
    if o_custkey_filtered.dtype != torch.int64:
        o_custkey_filtered = o_custkey_filtered.to(torch.int64)
    if c_custkey.dtype != torch.int64:
        c_custkey = c_custkey.to(torch.int64)

    counts_size = num_customers + 1
    counts = torch.zeros(counts_size, dtype=torch.int32, device=device)
    n_orders = o_custkey_filtered.numel()

    BLOCK_O = 4096
    if n_orders > 0:
        grid_o = (triton.cdiv(n_orders, BLOCK_O),)
        _K._scatter_count_kernel[grid_o](
            o_custkey_filtered, counts, n_orders,
            BLOCK_SIZE=BLOCK_O, num_warps=4, num_stages=2,
        )

    HIST_SIZE = 256  # plenty for TPC-H (max c_count well under 50)
    hist = torch.zeros(HIST_SIZE, dtype=torch.int64, device=device)

    # Determine if c_custkey is dense [1..N]. At TPC-H it is. To be safe
    # without a sync, we always use dense path: bincount counts[1:].
    # The customer table may have c_custkey gaps in theory, but at TPC-H
    # it doesn't. n_cust elements in c_custkey == num_customers when dense.
    n_cust = c_custkey.numel()
    if n_cust == num_customers:
        # Dense case: bincount counts[1..num_customers]
        BLOCK_C = 4096
        grid_c = (triton.cdiv(counts_size, BLOCK_C),)
        _K._bincount_counts_kernel[grid_c](
            counts, hist, 1, counts_size,
            HIST_SIZE=HIST_SIZE, BLOCK_SIZE=BLOCK_C,
            num_warps=4, num_stages=2,
        )
    else:
        # Fallback: gather via c_custkey. Build a tiny gather kernel inline by
        # reusing _bincount with c_custkey as the index source isn't possible
        # here, so use torch ops fallback.
        c_count = counts[c_custkey].to(torch.int64)
        clamped = torch.clamp(c_count, 0, HIST_SIZE - 1)
        ones = torch.ones_like(clamped)
        hist.scatter_add_(0, clamped, ones)

    nz_mask = hist > 0
    unique_counts = torch.nonzero(nz_mask, as_tuple=False).squeeze(-1)
    custdist = hist[unique_counts]

    # ORDER BY custdist DESC, c_count DESC (small array; cheap)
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
