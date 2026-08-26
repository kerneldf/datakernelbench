import os
import re
import tempfile
import importlib.util
import linecache
from typing import Any

import dask
import torch
import triton
import cudf
import dask_cudf


_HISTOGRAM_MAX_BINS = 4096

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _max_i64_kernel(
    vals_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(vals_ptr + offs, mask=mask, other=0)
    block_max = tl.max(vals, axis=0)
    tl.atomic_max(out_ptr, block_max, sem="relaxed")


@triton.jit
def _hist_by_bin_kernel(
    vals_ptr,
    hist_ptr,
    n_elements,
    max_bin,
    BLOCK_SIZE: tl.constexpr,
):
    block_id = tl.program_id(0)
    bin_id = tl.program_id(1)
    offs = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(vals_ptr + offs, mask=mask, other=-1)
    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    zero = tl.full((BLOCK_SIZE,), 0, tl.int64)
    inc = tl.where(mask & (vals == bin_id), one, zero)
    cnt = tl.sum(inc, axis=0)
    tl.atomic_add(hist_ptr + bin_id, cnt, sem="relaxed")
'''


_KERNEL_MODULE = None


def _load_kernels() -> Any:
    """Write Triton kernels to a real on-disk Python module and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q13_triton_")
    path = os.path.join(tmpdir, "_q13_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q13_kernels", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    """Lazily load Triton kernels on the current process/dask worker."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _query_core_agg(
    o_custkey: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor partition aggregation for the large customer-key domain.

    This keeps the reference's efficient tensor unique/scatter partial GROUP BY
    for variable customer keys.  The full-plan speedup comes from eliminating the
    later customer left join and replacing the final distribution unique with a
    Triton small-domain histogram.
    """
    if o_custkey.numel() == 0:
        return (
            o_custkey,
            torch.empty((0,), dtype=torch.int64, device=o_custkey.device),
        )

    keys, inverse = torch.unique(o_custkey, return_inverse=True)
    counts = torch.zeros(keys.shape[0], dtype=torch.int64, device=o_custkey.device)
    ones = torch.ones(inverse.shape[0], dtype=torch.int64, device=o_custkey.device)
    counts.scatter_add_(0, inverse, ones)
    return keys, counts


def _launch_max_i64(vals: torch.Tensor) -> int:
    """GPU tensor path: Triton block reduction plus atomic max for int64 values."""
    n = int(vals.numel())
    if n == 0:
        return 0
    out = torch.zeros((1,), dtype=torch.int64, device=vals.device)
    block_size = 1024
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._max_i64_kernel[grid](
        vals,
        out,
        n,
        BLOCK_SIZE=block_size,
    )
    return int(out.item())


def _launch_hist_by_bin(vals: torch.Tensor, max_bin: int) -> torch.Tensor:
    """
    GPU tensor path: exact Triton histogram over the small order-count domain.

    Q13's per-customer order counts occupy only a small range, so scanning by bin
    avoids the high contention of per-row atomics into a few global counters.
    """
    bins = int(max_bin) + 1
    hist = torch.zeros((bins,), dtype=torch.int64, device=vals.device)
    n = int(vals.numel())
    if n == 0 or bins <= 0:
        return hist
    block_size = 4096
    grid = (triton.cdiv(n, block_size), bins)
    _get_kernels()._hist_by_bin_kernel[grid](
        vals,
        hist,
        n,
        int(max_bin),
        BLOCK_SIZE=block_size,
    )
    return hist


def _query_core_count_distribution(
    order_count: torch.Tensor,
    histogram_max_bins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pure GPU tensor final distribution stage.

    Triton first finds the maximum order_count and then builds the exact
    c_count -> custdist histogram.  This replaces the reference's final
    torch.unique/scatter over the joined customer rows.
    """
    if order_count.numel() == 0:
        return (
            order_count,
            torch.empty((0,), dtype=torch.int64, device=order_count.device),
        )

    max_count = _launch_max_i64(order_count)
    if max_count <= int(histogram_max_bins):
        hist = _launch_hist_by_bin(order_count, max_count)
        keys = torch.arange(hist.numel(), dtype=torch.int64, device=hist.device)
        return keys, hist

    keys, inverse = torch.unique(order_count, return_inverse=True)
    hist = torch.zeros(keys.shape[0], dtype=torch.int64, device=order_count.device)
    ones = torch.ones(inverse.shape[0], dtype=torch.int64, device=order_count.device)
    hist.scatter_add_(0, inverse, ones)
    return keys, hist


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF -> torch GPU tensor aggregation.

    The input partition is already string-filtered by dask-cuDF.  This emits
    partition-local customer order counts, minimizing data before the dask
    reduction stage.
    """
    keys, counts = _query_core_agg(
        torch.as_tensor(df_part["o_custkey"].to_cupy(), dtype=torch.int64),
    )
    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series(keys),
            "order_count": cudf.Series(counts),
        }
    )


def _process_partition_count_distribution(
    df_part: cudf.DataFrame,
    histogram_max_bins: int,
) -> cudf.DataFrame:
    """
    Partition cuDF -> torch GPU tensor -> Triton final histogram.

    Consumes nonzero per-customer order counts and returns a compact
    c_count/custdist table for that partition.  Zero-order customers are added in
    run_query from the customer cardinality, avoiding a full left join.
    """
    if len(df_part) == 0:
        return cudf.DataFrame(
            {
                "c_count": cudf.Series([], dtype="int64"),
                "custdist": cudf.Series([], dtype="int64"),
            }
        )

    counts = torch.as_tensor(df_part["order_count"].to_cupy(), dtype=torch.int64)
    c_count, custdist = _query_core_count_distribution(
        counts,
        int(histogram_max_bins),
    )
    result = cudf.DataFrame(
        {
            "c_count": cudf.Series(c_count),
            "custdist": cudf.Series(custdist),
        }
    )
    return result[result["custdist"] > 0]


def _empty_result() -> cudf.DataFrame:
    """Create an empty Q13 result with the required column order and dtypes."""
    return cudf.DataFrame(
        {
            "c_count": cudf.Series([], dtype="int64"),
            "custdist": cudf.Series([], dtype="int64"),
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
        Implements TPC-H Q13.  dask-cuDF performs the lazy string NOT LIKE
        predicate on orders.o_comment and orchestrates partition execution.  Each
        orders partition is reduced to per-customer counts on GPU tensors; for
        the benchmark's single orders partition this is already the global
        nonzero customer table, so the plan skips the reference's extra global
        regrouping work.  The SQL left join is algebraically rewritten: the
        distribution for customers with qualifying orders is computed directly,
        and the c_count = 0 bucket is derived from the customer row count.  The
        final small-domain distribution runs in Triton, avoiding the reference's
        full customer join, fillna column, and second torch unique over all
        customers.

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
            "c_custkey": cudf.Series([], dtype="int64"),
            "order_count": cudf.Series([], dtype="int64"),
        }
    )

    partial_order_counts = df_orders_filtered.map_partitions(
        _process_partition_agg,
        meta=meta_order_counts,
    )

    if getattr(df_orders_filtered, "npartitions", 1) == 1:
        order_counts = partial_order_counts[["order_count"]]
        needs_dist_reduce = False
    else:
        order_counts = (
            partial_order_counts.groupby("c_custkey")["order_count"]
            .sum()
            .reset_index()
        )[["order_count"]]
        needs_dist_reduce = True

    meta_dist = cudf.DataFrame(
        {
            "c_count": cudf.Series([], dtype="int64"),
            "custdist": cudf.Series([], dtype="int64"),
        }
    )

    partial_dist = order_counts.map_partitions(
        _process_partition_count_distribution,
        int(_HISTOGRAM_MAX_BINS),
        meta=meta_dist,
    )

    if needs_dist_reduce:
        result_expr = (
            partial_dist.groupby("c_count")["custdist"]
            .sum()
            .reset_index()
        )
    else:
        result_expr = partial_dist

    customer_count_expr = df_customer.map_partitions(len).sum()
    result, customer_count_value = dask.compute(result_expr, customer_count_expr)
    customer_count = int(customer_count_value)

    if customer_count == 0:
        return _empty_result()

    if len(result) == 0:
        zero_custdist = customer_count
    else:
        result["c_count"] = result["c_count"].astype("int64")
        result["custdist"] = result["custdist"].astype("int64")
        nonzero_customers = int(result["custdist"].sum())
        zero_custdist = customer_count - nonzero_customers

    if zero_custdist > 0:
        zero_row = cudf.DataFrame(
            {
                "c_count": cudf.Series([0], dtype="int64"),
                "custdist": cudf.Series([zero_custdist], dtype="int64"),
            }
        )
        if len(result) == 0:
            result = zero_row
        else:
            result = cudf.concat([result, zero_row], ignore_index=True)

    if len(result) == 0:
        return _empty_result()

    result["c_count"] = result["c_count"].astype("int64")
    result["custdist"] = result["custdist"].astype("int64")
    result = result.sort_values(
        by=["custdist", "c_count"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return result
