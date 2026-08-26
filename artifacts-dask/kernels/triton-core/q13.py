import os
import re
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _max_i64_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(in_ptr + offs, mask=mask, other=-9223372036854775807)
    m = tl.max(vals, axis=0)
    tl.store(out_ptr + pid, m)


@triton.jit
def _min_i64_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(in_ptr + offs, mask=mask, other=9223372036854775807)
    m = tl.min(vals, axis=0)
    tl.store(out_ptr + pid, m)


@triton.jit
def _hist_i64_kernel(
    keys_ptr,
    hist_ptr,
    n_elements,
    base_key,
    hist_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    keys = tl.load(keys_ptr + offs, mask=mask, other=base_key)
    idx = keys - base_key
    keep = mask & (idx >= 0) & (idx < hist_size)
    safe_idx = tl.where(keep, idx, 0)
    tl.atomic_add(hist_ptr + safe_idx, 1, sem="relaxed", mask=keep)


@triton.jit
def _compact_nonzero_i64_kernel(
    hist_ptr,
    out_keys_ptr,
    out_counts_ptr,
    counter_ptr,
    base_key,
    hist_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < hist_size
    cnt = tl.load(hist_ptr + offs, mask=mask, other=0)
    keep = mask & (cnt != 0)
    ctr_ptrs = counter_ptr + tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    one = tl.full((BLOCK_SIZE,), 1, dtype=tl.int64)
    pos = tl.atomic_add(ctr_ptrs, one, sem="relaxed", mask=keep)
    tl.store(out_keys_ptr + pos, offs + base_key, mask=keep)
    tl.store(out_counts_ptr + pos, cnt, mask=keep)
'''


_KERNEL_MODULE = None
_REDUCE_BLOCK_SIZE = 1024
_SCAN_BLOCK_SIZE = 256
_DENSE_HIST_MAX_BINS = 100_000_000


def _ceil_div(a: int, b: int) -> int:
    """Host utility for Triton launch grids; avoids importing Triton in dask-tokenized objects."""
    return (a + b - 1) // b


def _load_kernels() -> Any:
    """Write Triton kernels to a real temporary Python file and import them lazily on each worker."""
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q13_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    """Return the lazily loaded Triton module; module state stores compiled kernels only, never results."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _triton_max_i64(x: torch.Tensor) -> int:
    """Reduce an int64 tensor to a Python max using Triton block reductions on GPU tensors."""
    n = int(x.numel())
    if n == 0:
        return -9223372036854775807
    kernels = _get_kernels()
    cur = x
    cur_n = n
    while cur_n > 1:
        blocks = _ceil_div(cur_n, _REDUCE_BLOCK_SIZE)
        out = torch.empty((blocks,), dtype=torch.int64, device=x.device)
        kernels._max_i64_kernel[(blocks,)](
            cur,
            out,
            cur_n,
            BLOCK_SIZE=_REDUCE_BLOCK_SIZE,
            num_warps=8,
        )
        cur = out
        cur_n = blocks
    return int(cur.item())


def _triton_min_i64(x: torch.Tensor) -> int:
    """Reduce an int64 tensor to a Python min using Triton block reductions on GPU tensors."""
    n = int(x.numel())
    if n == 0:
        return 9223372036854775807
    kernels = _get_kernels()
    cur = x
    cur_n = n
    while cur_n > 1:
        blocks = _ceil_div(cur_n, _REDUCE_BLOCK_SIZE)
        out = torch.empty((blocks,), dtype=torch.int64, device=x.device)
        kernels._min_i64_kernel[(blocks,)](
            cur,
            out,
            cur_n,
            BLOCK_SIZE=_REDUCE_BLOCK_SIZE,
            num_warps=8,
        )
        cur = out
        cur_n = blocks
    return int(cur.item())


def _fallback_unique_count(keys_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Correct sparse-range fallback using Torch unique when dense Triton histogram would be too large."""
    if keys_in.numel() == 0:
        return (
            keys_in,
            torch.empty((0,), dtype=torch.int64, device=keys_in.device),
        )
    keys, inverse = torch.unique(keys_in, return_inverse=True)
    counts = torch.zeros(keys.shape[0], dtype=torch.int64, device=keys_in.device)
    ones = torch.ones(inverse.shape[0], dtype=torch.int64, device=keys_in.device)
    counts.scatter_add_(0, inverse, ones)
    return keys, counts


def _triton_dense_count_i64(keys_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Count int64 keys with a Triton dense histogram.

    Runs inside each dask-cuDF partition after cudf columns are exposed as GPU tensors.
    For TPC-H Q13 key ranges are bounded and dense enough that this replaces the
    reference sort/unique/scatter path with linear GPU reductions, one atomic histogram
    pass, and one compaction pass, avoiding the expensive full-partition unique sort.
    """
    n = int(keys_in.numel())
    if n == 0:
        return (
            keys_in,
            torch.empty((0,), dtype=torch.int64, device=keys_in.device),
        )

    min_key = _triton_min_i64(keys_in)
    max_key = _triton_max_i64(keys_in)
    if max_key < min_key:
        return (
            torch.empty((0,), dtype=torch.int64, device=keys_in.device),
            torch.empty((0,), dtype=torch.int64, device=keys_in.device),
        )

    hist_size = int(max_key - min_key + 1)
    if hist_size <= 0 or hist_size > _DENSE_HIST_MAX_BINS:
        return _fallback_unique_count(keys_in)

    kernels = _get_kernels()
    hist = torch.zeros((hist_size,), dtype=torch.int64, device=keys_in.device)

    n_blocks = _ceil_div(n, _SCAN_BLOCK_SIZE)
    kernels._hist_i64_kernel[(n_blocks,)](
        keys_in,
        hist,
        n,
        int(min_key),
        hist_size,
        BLOCK_SIZE=_SCAN_BLOCK_SIZE,
        num_warps=4,
    )

    out_keys = torch.empty((hist_size,), dtype=torch.int64, device=keys_in.device)
    out_counts = torch.empty((hist_size,), dtype=torch.int64, device=keys_in.device)
    counter = torch.zeros((1,), dtype=torch.int64, device=keys_in.device)

    hist_blocks = _ceil_div(hist_size, _SCAN_BLOCK_SIZE)
    kernels._compact_nonzero_i64_kernel[(hist_blocks,)](
        hist,
        out_keys,
        out_counts,
        counter,
        int(min_key),
        hist_size,
        BLOCK_SIZE=_SCAN_BLOCK_SIZE,
        num_warps=4,
    )

    nnz = int(counter.item())
    return out_keys[:nnz], out_counts[:nnz]


def _query_core_agg(
    o_custkey: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Partition GPU tensor hot path for order counts.

    Counts qualifying orders per customer inside one cudf partition using Triton:
    GPU min/max reductions size the dense key range, a fused atomic histogram counts
    keys, and a compaction kernel emits only nonzero groups. This is intended to be
    faster than the reference torch.unique + scatter path for the dense TPC-H customer
    key domain because it avoids sorting the full orders partition.
    """
    return _triton_dense_count_i64(o_custkey)


def _process_partition_agg(
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    keys, counts = _query_core_agg(
        torch.as_tensor(df_part["o_custkey"].to_cupy(), dtype=torch.int64),
    )
    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series(keys),
            "order_count": cudf.Series(counts),
        }
    )


def _query_core_final(
    c_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Partition GPU tensor hot path for the final customer-count distribution.

    Counts customers by their order count using the same Triton dense histogram path.
    The c_count domain is very small for Q13, so the histogram and compaction replace
    torch.unique with a few linear GPU passes and minimal temporary data.
    """
    return _triton_dense_count_i64(c_count)


def _process_partition_final(
    df_part: cudf.DataFrame,
) -> cudf.DataFrame:
    keys, custdist = _query_core_final(
        torch.as_tensor(df_part["c_count"].to_cupy(), dtype=torch.int64),
    )
    return cudf.DataFrame(
        {
            "c_count": cudf.Series(keys),
            "custdist": cudf.Series(custdist),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    comment_word_1: str = "special",
    comment_word_2: str = "requests",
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
            LEFT OUTER JOIN orders
                ON c_custkey = o_custkey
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
        Implements TPC-H Q13-style customer order distribution. Orders whose comments
        contain `special` followed later by `requests` are excluded before aggregation.
        The remaining orders are counted per customer using partition-local Torch
        groupby partials and a global dask-cudf reduction. The result is left-joined
        to all customers so customers with zero qualifying orders are preserved.
        A second Torch partition-local groupby computes the distribution of customers
        by order count, followed by a global dask-cudf reduction and final ordering.

    Params:
        comment_word_1 (str): first LIKE literal, default "special".
        comment_word_2 (str): second LIKE literal, default "requests".
    """
    df_customer = tables["customer"][["c_custkey"]]
    df_orders = tables["orders"]

    comment_regex = f"{re.escape(comment_word_1)}.*{re.escape(comment_word_2)}"

    df_orders_filtered = df_orders[
        ~df_orders["o_comment"].str.contains(comment_regex, regex=True, na=True)
    ][["o_custkey"]]

    meta_order_counts = cudf.DataFrame(
        {
            "c_custkey": cudf.Series(dtype="int64"),
            "order_count": cudf.Series(dtype="int64"),
        }
    )

    partial_order_counts = df_orders_filtered.map_partitions(
        _process_partition_agg,
        meta=meta_order_counts,
    )

    order_counts = (
        partial_order_counts.groupby("c_custkey")["order_count"]
        .sum()
        .reset_index()
    )

    joined = df_customer.merge(order_counts, on="c_custkey", how="left")
    joined = joined.assign(
        c_count=joined["order_count"].fillna(0).astype("int64")
    )[["c_count"]]

    meta_dist = cudf.DataFrame(
        {
            "c_count": cudf.Series(dtype="int64"),
            "custdist": cudf.Series(dtype="int64"),
        }
    )

    partial_dist = joined.map_partitions(
        _process_partition_final,
        meta=meta_dist,
    )

    result = (
        partial_dist.groupby("c_count")["custdist"]
        .sum()
        .reset_index()
        .compute()
    )

    result = result.sort_values(
        by=["custdist", "c_count"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return result
