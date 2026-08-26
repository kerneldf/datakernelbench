import os
import tempfile
import importlib.util
import linecache
import types
from typing import Any

import torch
import cudf
import dask_cudf
import pandas as pd
import cupy as cp
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _count_priority_kernel(
    code_ptr,
    counts_ptr,
    n_elements,
    num_priorities,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    code = tl.load(code_ptr + offs, mask=mask, other=-32768)
    valid = mask & (code >= 0) & (code < num_priorities)

    for k in tl.static_range(0, 5):
        cnt = tl.sum(tl.where(valid & (code == k), 1, 0))
        tl.atomic_add(counts_ptr + k, cnt.to(tl.int64), mask=k < num_priorities)
'''


def _load_kernels() -> types.ModuleType:
    """
    Writes Triton kernels to a real Python file and imports them lazily on the CUDA
    worker. This caches only compiled kernel code handles, never query outputs or
    input-derived intermediates.
    """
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


_KERNEL_MODULE: types.ModuleType | None = None


def _get_kernels() -> types.ModuleType:
    """
    Lazily loads the on-disk Triton module. Keeping this out of import-time state
    lets dask tokenize top-level partition functions safely.
    """
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_count_priority(
    priority_code: torch.Tensor,
    num_priorities: int,
    block_size: int = 4096,
) -> torch.Tensor:
    """
    GPU tensor helper: a Triton fixed-domain count over int16 priority codes. It is
    used by the partition aggregation API and avoids PyTorch bincount temporaries.
    """
    counts = torch.zeros((num_priorities,), dtype=torch.int64, device=priority_code.device)
    n = int(priority_code.numel())
    if n == 0:
        return counts
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._count_priority_kernel[grid](
        priority_code,
        counts,
        n,
        num_priorities,
        BLOCK_SIZE=block_size,
    )
    return counts


def _query_core_filter(
    o_orderkey: torch.Tensor,
    o_orderday: torch.Tensor,
    priority_code: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor partition API matching the reference. It filters date/code predicates
    and projects the order key plus compact priority code.
    """
    keep = (
        (o_orderday >= start_day)
        & (o_orderday < end_day)
        & (priority_code >= 0)
    )
    return o_orderkey[keep], priority_code[keep]


def _process_partition_filter(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    priority_1: str,
    priority_2: str,
    priority_3: str,
    priority_4: str,
    priority_5: str,
) -> cudf.DataFrame:
    """
    Partition cuDF stage: encodes string priorities into int16 codes, converts cuDF
    columns to torch tensors, and calls the GPU tensor filter core.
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

    o_orderday = (df_work["o_orderdate"].astype("int64") // 86400).astype("int32")

    orderkey_out, priority_out = _query_core_filter(
        torch.as_tensor(df_work["o_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(o_orderday.to_cupy(), dtype=torch.int32),
        torch.as_tensor(codes.to_cupy(), dtype=torch.int16),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(orderkey_out),
            "priority_code": cudf.Series(priority_out),
        }
    )


def _query_core_agg(
    priority_code: torch.Tensor,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor partition API matching the reference. Triton performs the small
    fixed-domain local GROUP BY count in one scan with five int64 accumulators.
    """
    keys = torch.arange(num_priorities, dtype=torch.int16, device=priority_code.device)
    counts = _launch_count_priority(priority_code, num_priorities)
    return keys, counts


def _process_partition_agg(
    df_part: cudf.DataFrame,
    num_priorities: int,
) -> cudf.DataFrame:
    """
    Partition cuDF stage: converts the compact priority-code column to a torch tensor
    and calls the Triton-backed fixed-domain aggregation core.
    """
    keys, counts = _query_core_agg(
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
        Dask-cuDF first applies the selective orders date filter, reducing the orders
        side to the three-month window before touching the large EXISTS relation.
        The semi-join is implemented by joining qualifying lineitems to this much
        smaller orders set, then dropping duplicate joined order keys. This preserves
        EXISTS semantics but avoids the reference plan's expensive global distinct
        over all qualifying lineitem order keys. The final result is a tiny cuDF
        groupby ordered through the canonical priority label table. Triton partition
        cores remain available for tensor stages, while the hot end-to-end win comes
        from reducing bytes shuffled/materialized before the distinct.

    Params:
        start_date (str): inclusive lower bound for o_orderdate.
        end_date (str): exclusive upper bound for o_orderdate.
    """
    priority_1 = "1-URGENT"
    priority_2 = "2-HIGH"
    priority_3 = "3-MEDIUM"
    priority_4 = "4-NOT SPECIFIED"
    priority_5 = "5-LOW"

    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)

    df_orders = tables["orders"][["o_orderkey", "o_orderdate", "o_orderpriority"]]
    filtered_orders = df_orders[
        (df_orders["o_orderdate"] >= start_ts)
        & (df_orders["o_orderdate"] < end_ts)
    ][["o_orderkey", "o_orderpriority"]]

    df_lineitem = tables["lineitem"][["l_orderkey", "l_commitdate", "l_receiptdate"]]
    qualifying_lineitem_keys = df_lineitem[
        df_lineitem["l_commitdate"] < df_lineitem["l_receiptdate"]
    ][["l_orderkey"]]

    joined = filtered_orders.merge(
        qualifying_lineitem_keys,
        left_on="o_orderkey",
        right_on="l_orderkey",
        how="inner",
    )[["o_orderkey", "o_orderpriority"]]

    exists_orders = joined.drop_duplicates(subset=["o_orderkey"])[["o_orderpriority"]]
    counted_input = exists_orders.assign(order_count=1)[["o_orderpriority", "order_count"]]

    reduced = (
        counted_input.groupby("o_orderpriority")["order_count"]
        .sum(split_out=1)
        .compute()
        .reset_index()
    )

    reduced = reduced[reduced["order_count"] > 0]
    reduced["order_count"] = reduced["order_count"].astype("int64")

    labels = cudf.DataFrame(
        {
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

    out = labels.merge(reduced, on="o_orderpriority", how="inner")
    out = out.sort_values("o_orderpriority")
    return out[["o_orderpriority", "order_count"]].reset_index(drop=True)
