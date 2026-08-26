import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cupy as cp
import torch
import triton
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _priority_count_kernel(
    code_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    codes = tl.load(code_ptr + offs, mask=mask, other=-1)

    c0 = tl.sum(tl.where(mask & (codes == 0), 1, 0), axis=0)
    c1 = tl.sum(tl.where(mask & (codes == 1), 1, 0), axis=0)
    c2 = tl.sum(tl.where(mask & (codes == 2), 1, 0), axis=0)
    c3 = tl.sum(tl.where(mask & (codes == 3), 1, 0), axis=0)
    c4 = tl.sum(tl.where(mask & (codes == 4), 1, 0), axis=0)

    tl.atomic_add(out_ptr + 0, c0.to(tl.int64), sem="relaxed")
    tl.atomic_add(out_ptr + 1, c1.to(tl.int64), sem="relaxed")
    tl.atomic_add(out_ptr + 2, c2.to(tl.int64), sem="relaxed")
    tl.atomic_add(out_ptr + 3, c3.to(tl.int64), sem="relaxed")
    tl.atomic_add(out_ptr + 4, c4.to(tl.int64), sem="relaxed")
'''


_KERNEL_MODULE: Any = None


def _load_kernels() -> Any:
    tmpdir = tempfile.mkdtemp(prefix="q4_triton_")
    path = os.path.join(tmpdir, "_q4_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q4_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_priority_count(
    priority_code: torch.Tensor,
    num_priorities: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU tensor/Triton launcher: counts the five fixed order-priority codes in one
    coalesced pass over an int16 tensor. This avoids materializing boolean masks or
    invoking torch.bincount on each partition.
    """
    out = torch.zeros((num_priorities,), dtype=torch.int64, device=priority_code.device)
    n = int(priority_code.numel())
    if n == 0:
        return out
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._priority_count_kernel[grid](
        priority_code,
        out,
        n,
        BLOCK_SIZE=block_size,
    )
    return out


def _query_core_count(
    priority_code: torch.Tensor,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pure GPU tensor core for the partition aggregate. Triton performs the hot-path
    fixed-cardinality GROUP BY count in a single fused scan, returning tiny GPU
    tensors for the dask/cuDF reduction layer.
    """
    counts = _launch_priority_count(priority_code, num_priorities)
    keys = torch.arange(num_priorities, dtype=torch.int16, device=priority_code.device)
    return keys, counts


def _process_partition_orders(
    df_part: cudf.DataFrame,
    priority_1: str,
    priority_2: str,
    priority_3: str,
    priority_4: str,
    priority_5: str,
) -> cudf.DataFrame:
    """
    Partition cuDF stage: receives already date-filtered orders, encodes the small
    string domain o_orderpriority into int16 codes, and returns only the join key plus
    code. Date filtering is intentionally performed lazily by dask-cuDF before this
    function so expensive string comparisons touch only the qualifying order range.
    """
    df_work = df_part.reset_index(drop=True)
    n = int(df_work.shape[0])

    priority_col = df_work["o_orderpriority"]
    codes = cudf.Series(cp.full(n, -1, dtype=cp.int16))

    codes[priority_col == priority_1] = 0
    codes[priority_col == priority_2] = 1
    codes[priority_col == priority_3] = 2
    codes[priority_col == priority_4] = 3
    codes[priority_col == priority_5] = 4

    out = cudf.DataFrame(
        {
            "o_orderkey": df_work["o_orderkey"].astype("int64"),
            "priority_code": codes.astype("int16"),
        }
    )
    out = out[out["priority_code"] >= 0]
    return out.reset_index(drop=True)


def _process_partition_count(
    df_part: cudf.DataFrame,
    num_priorities: int,
) -> cudf.DataFrame:
    """
    Partition tensor stage: converts the compact priority_code column to a CUDA torch
    tensor and calls the Triton fused counter. The output is always five rows per
    partition, making the final dask/cuDF reduction tiny.
    """
    keys, counts = _query_core_count(
        torch.as_tensor(df_part["priority_code"].to_cupy(), dtype=torch.int16),
        num_priorities,
    )
    return cudf.DataFrame(
        {
            "priority_code": cudf.Series(keys),
            "order_count": cudf.Series(counts),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1993-07-01",
    end_date: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            o_orderpriority,
            count(*) AS order_count
        FROM
            orders
        WHERE
            o_orderdate >= CAST('1993-07-01' AS date)
            AND o_orderdate < CAST('1993-10-01' AS date)
            AND EXISTS (
                SELECT
                    *
                FROM
                    lineitem
                WHERE
                    l_orderkey = o_orderkey
                    AND l_commitdate < l_receiptdate)
        GROUP BY
            o_orderpriority
        ORDER BY
            o_orderpriority;

    Description:
        dask-cuDF first applies the selective orders date predicate lazily, then a
        partition cuDF stage encodes o_orderpriority strings into compact int16 codes.
        Instead of building distinct qualifying lineitem keys for the whole lineitem
        table up front, the plan hash-joins all lineitems against the small date-range
        orders set, filters l_commitdate < l_receiptdate on the much smaller joined
        result, and then drops duplicate order keys to implement EXISTS semantics.
        The final fixed-cardinality GROUP BY is executed per partition by a Triton
        fused scan/count kernel over priority_code, followed by a tiny materialized
        cuDF reduction and label restoration.

        This should be faster than the reference because it avoids string encoding on
        all orders, avoids a global lineitem drop_duplicates before restricting to the
        date-range orders, and replaces the per-partition torch mask/bincount aggregate
        with one coalesced Triton pass and no temporary masks.

    Params:
        start_date (str): inclusive lower bound for o_orderdate.
        end_date (str): exclusive upper bound for o_orderdate.
    """
    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)

    priority_1 = "1-URGENT"
    priority_2 = "2-HIGH"
    priority_3 = "3-MEDIUM"
    priority_4 = "4-NOT SPECIFIED"
    priority_5 = "5-LOW"
    num_priorities = 5

    df_orders = tables["orders"][["o_orderkey", "o_orderdate", "o_orderpriority"]]
    df_orders = df_orders[
        (df_orders["o_orderdate"] >= start_ts)
        & (df_orders["o_orderdate"] < end_ts)
    ][["o_orderkey", "o_orderpriority"]]

    meta_orders = cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(dtype="int64"),
            "priority_code": cudf.Series(dtype="int16"),
        }
    )

    orders_key_code = df_orders.map_partitions(
        _process_partition_orders,
        priority_1,
        priority_2,
        priority_3,
        priority_4,
        priority_5,
        meta=meta_orders,
    )

    df_lineitem = tables["lineitem"][["l_orderkey", "l_commitdate", "l_receiptdate"]]

    joined = df_lineitem.merge(
        orders_key_code,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    qualifying_orders = joined[
        joined["l_commitdate"] < joined["l_receiptdate"]
    ][["o_orderkey", "priority_code"]].drop_duplicates(subset=["o_orderkey"])[
        ["priority_code"]
    ]

    meta_counts = cudf.DataFrame(
        {
            "priority_code": cudf.Series(dtype="int16"),
            "order_count": cudf.Series(dtype="int64"),
        }
    )

    partials = qualifying_orders.map_partitions(
        _process_partition_count,
        num_priorities,
        meta=meta_counts,
    )

    partials_df = partials.compute()
    reduced = (
        partials_df.groupby("priority_code", sort=False)["order_count"]
        .sum()
        .reset_index()
    )

    reduced = reduced[reduced["order_count"] > 0]
    reduced["priority_code"] = reduced["priority_code"].astype("int16")
    reduced["order_count"] = reduced["order_count"].astype("int64")

    labels = cudf.DataFrame(
        {
            "priority_code": cudf.Series([0, 1, 2, 3, 4], dtype="int16"),
            "o_orderpriority": cudf.Series(
                [
                    priority_1,
                    priority_2,
                    priority_3,
                    priority_4,
                    priority_5,
                ],
                dtype="object",
            ),
        }
    )

    out = labels.merge(reduced, on="priority_code", how="inner")
    out = out.sort_values("o_orderpriority")
    return out[["o_orderpriority", "order_count"]].reset_index(drop=True)
