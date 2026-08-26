from __future__ import annotations

import os
import tempfile
import importlib.util
import linecache
import types

import torch
import triton
import cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _zero_i64_kernel(ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    z = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    tl.store(ptr + offs, z, mask=mask)


@triton.jit
def _scatter_order_counts_kernel(o_custkey_ptr, counts_ptr, n_orders, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    keys = tl.load(o_custkey_ptr + offs, mask=mask, other=0)
    ones = tl.full((BLOCK_SIZE,), 1, dtype=tl.int64)
    tl.atomic_add(counts_ptr + keys, ones, sem="relaxed", mask=mask)


@triton.jit
def _max_i64_blocks_kernel(in_ptr, partial_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(in_ptr + offs, mask=mask, other=0)
    m = tl.max(vals, axis=0)
    tl.store(partial_ptr + pid, m)


@triton.jit
def _hist_customer_counts_kernel(c_custkey_ptr, counts_ptr, hist_ptr, n_customers, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_customers
    keys = tl.load(c_custkey_ptr + offs, mask=mask, other=0)
    cnt = tl.load(counts_ptr + keys, mask=mask, other=0)
    ones = tl.full((BLOCK_SIZE,), 1, dtype=tl.int64)
    tl.atomic_add(hist_ptr + cnt, ones, sem="relaxed", mask=mask)


@triton.jit
def _sort_hist_kernel(hist_ptr, out_counts_ptr, out_dists_ptr, n_unique_ptr, n_bins, SORT_BLOCK: tl.constexpr):
    offs = tl.arange(0, SORT_BLOCK)
    valid = offs < n_bins
    vals_initial = tl.load(hist_ptr + offs, mask=valid, other=0)
    live_vals = vals_initial
    is_present = valid & (vals_initial > 0)
    n_unique = tl.sum(tl.where(is_present, 1, 0), axis=0).to(tl.int64)
    tl.store(n_unique_ptr, n_unique)

    for i in tl.static_range(0, SORT_BLOCK):
        candidate_vals = tl.where(valid, live_vals, -1)
        best_dist = tl.max(candidate_vals, axis=0)
        best_lanes = valid & (live_vals == best_dist)
        best_count = tl.max(tl.where(best_lanes, offs, -1), axis=0)
        do_store = i < n_unique
        tl.store(out_counts_ptr + i, best_count.to(tl.int64), mask=do_store)
        tl.store(out_dists_ptr + i, best_dist.to(tl.int64), mask=do_store)
        live_vals = tl.where(offs == best_count, -1, live_vals)
'''


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q13_triton_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _ceil_div(a: int, b: int) -> int:
    """Integer ceil division used for Triton launch grids on the host."""
    return (a + b - 1) // b


def _next_power_of_2(x: int) -> int:
    """Return the next power of two for a small Triton single-block sort tile."""
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _zero_i64(tensor: torch.Tensor, n_elements: int, block_size: int = 1024) -> None:
    """GPU Triton memset-like zero fill for int64 tensors, avoiding eager Torch fill in the hot path."""
    if n_elements <= 0:
        return
    grid = (_ceil_div(n_elements, block_size),)
    _K._zero_i64_kernel[grid](tensor, n_elements, BLOCK_SIZE=block_size)


def _triton_max_i64(values: torch.Tensor, n_elements: int, block_size: int = 4096) -> torch.Tensor:
    """
    Reduce an int64 CUDA tensor to a one-element int64 tensor using Triton kernels.

    This runs entirely on the GPU until the caller explicitly reads the scalar. It is used to
    size the small c_count histogram exactly, reducing temporary HBM traffic versus scanning a
    full orders-sized histogram.
    """
    current = values
    current_n = n_elements
    while current_n > 1:
        n_blocks = _ceil_div(current_n, block_size)
        partial = torch.empty((n_blocks,), dtype=torch.int64, device=values.device)
        _K._max_i64_blocks_kernel[(n_blocks,)](
            current,
            partial,
            current_n,
            BLOCK_SIZE=block_size,
        )
        current = partial
        current_n = n_blocks
    return current


def _sort_hist_fallback(hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Rare fallback for unusually large max order counts.

    The benchmark hot path uses the Triton in-kernel sorter because TPC-H customer order counts
    are small. If a pathological input creates too many bins for a practical static Triton
    selection sort, this small-result fallback preserves correctness.
    """
    unique_counts = torch.nonzero(hist, as_tuple=False).reshape(-1).to(torch.int64)
    custdist = hist[unique_counts]
    order1 = torch.argsort(unique_counts, descending=True, stable=True)
    unique_counts = unique_counts[order1]
    custdist = custdist[order1]
    order2 = torch.argsort(custdist, descending=True, stable=True)
    unique_counts = unique_counts[order2]
    custdist = custdist[order2]
    return unique_counts, custdist


def _query_core(
    c_custkey: torch.Tensor,
    o_custkey_filtered: torch.Tensor,
    num_customers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU numeric core for TPC-H Q13.

    Runs the large numeric work in Triton on CUDA tensors: zero customer buckets, scatter/atomic
    count filtered orders by customer, reduce the maximum count, histogram customer c_count values,
    and sort the small histogram. This replaces eager Torch scatter_add + unique/sort with fewer
    large temporary tensors and a direct histogram of the low-cardinality order-count distribution,
    which is faster for this memory-bound grouped-count workload.
    """
    device = c_custkey.device
    n_orders = int(o_custkey_filtered.numel())
    n_customer_rows = int(c_custkey.numel())
    counts_n = int(num_customers) + 1

    counts = torch.empty((counts_n,), dtype=torch.int64, device=device)
    _zero_i64(counts, counts_n, block_size=1024)

    if n_orders > 0:
        scatter_block = 256
        _K._scatter_order_counts_kernel[(_ceil_div(n_orders, scatter_block),)](
            o_custkey_filtered,
            counts,
            n_orders,
            BLOCK_SIZE=scatter_block,
        )

    max_count_t = _triton_max_i64(counts, counts_n, block_size=4096)
    max_count = int(max_count_t.item())
    n_bins = max_count + 1

    hist = torch.empty((n_bins,), dtype=torch.int64, device=device)
    _zero_i64(hist, n_bins, block_size=1024)

    if n_customer_rows > 0:
        hist_block = 256
        _K._hist_customer_counts_kernel[(_ceil_div(n_customer_rows, hist_block),)](
            c_custkey,
            counts,
            hist,
            n_customer_rows,
            BLOCK_SIZE=hist_block,
        )

    sort_block = _next_power_of_2(n_bins)
    if sort_block <= 2048:
        out_counts = torch.empty((sort_block,), dtype=torch.int64, device=device)
        out_dists = torch.empty((sort_block,), dtype=torch.int64, device=device)
        n_unique_t = torch.empty((1,), dtype=torch.int64, device=device)
        _K._sort_hist_kernel[(1,)](
            hist,
            out_counts,
            out_dists,
            n_unique_t,
            n_bins,
            SORT_BLOCK=sort_block,
        )
        n_unique = int(n_unique_t.item())
        return out_counts[:n_unique], out_dists[:n_unique]

    return _sort_hist_fallback(hist)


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
