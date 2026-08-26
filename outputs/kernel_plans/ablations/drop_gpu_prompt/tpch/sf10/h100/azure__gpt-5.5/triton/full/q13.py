import os
import re
import tempfile
import importlib.util
import linecache
from types import ModuleType

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _count_orders_masked_kernel(
    o_custkey_ptr,
    keep_ptr,
    counts_ptr,
    n_orders,
    num_customers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_orders

    keep = tl.load(keep_ptr + offs, mask=in_bounds, other=0)
    cust = tl.load(o_custkey_ptr + offs, mask=in_bounds, other=0)

    valid = in_bounds & keep & (cust >= 0) & (cust <= num_customers)
    one = tl.full((BLOCK_SIZE,), 1, tl.int32)
    tl.atomic_add(counts_ptr + cust, one, sem="relaxed", mask=valid)


@triton.jit
def _max_counts_kernel(
    counts_ptr,
    partial_max_ptr,
    n_counts,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_counts
    vals = tl.load(counts_ptr + offs, mask=mask, other=0)
    m = tl.max(vals, axis=0)
    tl.store(partial_max_ptr + pid, m)


@triton.jit
def _hist_customer_counts_kernel(
    c_custkey_ptr,
    counts_ptr,
    hist_ptr,
    n_customers,
    num_customers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_customers

    cust = tl.load(c_custkey_ptr + offs, mask=in_bounds, other=0)
    valid = in_bounds & (cust >= 0) & (cust <= num_customers)
    cnt = tl.load(counts_ptr + cust, mask=valid, other=0)

    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    tl.atomic_add(hist_ptr + cnt, one, sem="relaxed", mask=valid)
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q13_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Failed to create import specification for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _sql_like_to_contains_regex(pattern: str) -> str:
    """
    Convert the Q13 SQL LIKE pattern to a cuDF contains regex.

    This runs on the host and is used only for cuDF string filtering.  The default
    '%special%requests%' is emitted as 'special.*requests', matching the reference
    cuDF expression while avoiding an unnecessary leading/trailing regex wildcard.
    """
    if pattern == "%special%requests%":
        return "special.*requests"

    out: list[str] = []
    for ch in pattern:
        if ch == "%":
            out.append(".*")
        elif ch == "_":
            out.append(".")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def _launch_count_orders(
    o_custkey: torch.Tensor,
    order_keep_mask: torch.Tensor,
    counts: torch.Tensor,
    num_customers: int,
    block_size: int,
) -> None:
    """
    Count qualifying orders per customer in one Triton GPU pass.

    The cuDF string predicate has already produced a boolean mask.  This kernel
    fuses reading that mask with reading o_custkey and atomically accumulating an
    int32 per-customer count, avoiding the reference's materialized filtered
    orders table and PyTorch scatter_add temporary.
    """
    n_orders = int(o_custkey.numel())
    if n_orders == 0:
        return
    grid = (triton.cdiv(n_orders, block_size),)
    _K._count_orders_masked_kernel[grid](
        o_custkey,
        order_keep_mask,
        counts,
        n_orders,
        num_customers,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )


def _launch_max_count(
    counts: torch.Tensor,
    block_size: int,
) -> int:
    """
    Reduce per-customer counts to the maximum count using Triton on the GPU.

    This scans only the compact counts array, then performs a tiny Torch max over
    per-block maxima.  It avoids allocating a histogram as large as the orders
    table while keeping the bulk reduction in Triton.
    """
    n_counts = int(counts.numel())
    if n_counts == 0:
        return 0
    n_blocks = triton.cdiv(n_counts, block_size)
    partial_max = torch.empty(n_blocks, dtype=torch.int32, device=counts.device)
    _K._max_counts_kernel[(n_blocks,)](
        counts,
        partial_max,
        n_counts,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return int(partial_max.max().item())


def _launch_hist_customer_counts(
    c_custkey: torch.Tensor,
    counts: torch.Tensor,
    hist: torch.Tensor,
    num_customers: int,
    block_size: int,
) -> None:
    """
    Build the c_count -> custdist histogram in Triton on the GPU.

    This implements the LEFT OUTER JOIN semantics by scanning every customer key,
    loading its precomputed order count (zero if no qualifying orders), and
    atomically incrementing the count distribution.  It avoids materializing the
    reference's per-customer c_count vector before grouping.
    """
    n_customers = int(c_custkey.numel())
    if n_customers == 0:
        return
    grid = (triton.cdiv(n_customers, block_size),)
    _K._hist_customer_counts_kernel[grid](
        c_custkey,
        counts,
        hist,
        n_customers,
        num_customers,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )


def _finalize_histogram(hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compact and order the small final histogram on GPU tensors.

    The expensive scans and aggregations run in Triton.  At this point the vector
    length is max(c_count)+1, typically tiny for TPC-H Q13, so Torch tensor
    compaction/sorting is not the hot path.  Ordering matches the reference:
    custdist DESC, then c_count DESC.
    """
    keep = hist > 0
    c_count = torch.arange(hist.numel(), dtype=torch.int64, device=hist.device)[keep]
    custdist = hist[keep]

    if int(c_count.numel()) > 1:
        order1 = torch.argsort(c_count, descending=True, stable=True)
        c_count = c_count[order1]
        custdist = custdist[order1]

        order2 = torch.argsort(custdist, descending=True, stable=True)
        c_count = c_count[order2]
        custdist = custdist[order2]

    return c_count, custdist


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey: torch.Tensor,
    order_keep_mask: torch.Tensor,
    num_customers: int,
    count_block_size: int = 256,
    reduce_block_size: int = 1024,
    hist_block_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU implementation of TPC-H Q13 numeric aggregation.

    Triton performs the memory-bound hot path:
    1. masked order scan -> per-customer counts,
    2. counts max reduction,
    3. customer scan -> c_count histogram.

    Compared with the reference Torch plan, this avoids filtered-order
    materialization, avoids scatter_add over a compacted temporary, uses int32 for
    internal order counts, and emits only the small final grouped result.
    """
    counts = torch.zeros(
        num_customers + 1,
        dtype=torch.int32,
        device=o_custkey.device,
    )

    _launch_count_orders(
        o_custkey=o_custkey,
        order_keep_mask=order_keep_mask,
        counts=counts,
        num_customers=num_customers,
        block_size=count_block_size,
    )

    max_count = _launch_max_count(counts=counts, block_size=reduce_block_size)
    hist = torch.zeros(max_count + 1, dtype=torch.int64, device=o_custkey.device)

    _launch_hist_customer_counts(
        c_custkey=c_custkey,
        counts=counts,
        hist=hist,
        num_customers=num_customers,
        block_size=hist_block_size,
    )

    return _finalize_histogram(hist)


def run_query(
    tables: dict[str, cudf.DataFrame],
    comment_pattern: str = "%special%requests%",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_count,
            count(*) AS custdist
        FROM (
            SELECT
                c_custkey,
                count(o_orderkey)
            FROM
                customer
            LEFT OUTER JOIN orders ON c_custkey = o_custkey
                AND o_comment NOT LIKE '%special%requests%'
            GROUP BY
                c_custkey
        ) AS c_orders (c_custkey, c_count)
        GROUP BY
            c_count
        ORDER BY
            custdist DESC,
            c_count DESC;

    Description:
        TPC-H Q13 customer distribution by number of qualifying orders.  cuDF runs
        the string predicate on o_comment, which is the appropriate layer for GPU
        strings.  The numeric hot path then stays in fused Triton GPU kernels:
        the order mask and o_custkey are scanned directly into per-customer
        counts, the maximum count is reduced, and customers are scanned into the
        final count histogram.  This should be faster than the reference because
        it avoids materializing filtered_orders, avoids large eager PyTorch
        scatter/gather/unique intermediates, uses smaller int32 internal counts,
        and performs the memory-bound scans with simple coalesced Triton kernels.

    Params:
        tables: Dictionary containing cuDF DataFrames for at least "customer" and
            "orders".
        comment_pattern: SQL LIKE pattern excluded from orders via NOT LIKE.
            The default matches TPC-H Q13: '%special%requests%'.

    Returns:
        cuDF DataFrame with columns ["c_count", "custdist"], both int64, ordered
        by custdist descending and c_count descending.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    regex = _sql_like_to_contains_regex(comment_pattern)
    order_keep = ~df_orders["o_comment"].str.contains(regex, regex=True)

    c_custkey_t = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    o_custkey_t = torch.as_tensor(df_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    order_keep_t = torch.as_tensor(order_keep.to_cupy(), dtype=torch.bool)

    num_customers = int(df_customer["c_custkey"].max())

    c_count_t, custdist_t = _query_core(
        c_custkey=c_custkey_t,
        o_custkey=o_custkey_t,
        order_keep_mask=order_keep_t,
        num_customers=num_customers,
    )

    return cudf.DataFrame(
        {
            "c_count": c_count_t,
            "custdist": custdist_t,
        }
    )
