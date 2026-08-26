import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cupy as cp
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _dense_order_quantity_kernel(
    key_ptr,
    qty_ptr,
    sums_ptr,
    n_elements: tl.constexpr,
    max_key: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    keys = tl.load(key_ptr + offs, mask=mask, other=-1)
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0)

    keep = mask & (keys >= 0) & (keys <= max_key)
    tl.atomic_add(sums_ptr + keys, tl.where(keep, qty, 0.0), sem="relaxed", mask=keep)
'''


_KERNEL_MODULE: Any = None


def _load_kernels() -> Any:
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_q18_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q18_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _empty_qual_orders() -> cudf.DataFrame:
    return cudf.DataFrame(
        {
            "o_orderkey": cudf.Series([], dtype="int64"),
            "sum(l_quantity)": cudf.Series([], dtype="float64"),
        }
    )


def _launch_dense_order_quantity(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    max_key: int,
    block_size: int = 1024,
) -> torch.Tensor:
    n = int(l_orderkey.numel())
    sums = torch.zeros(max_key + 1, dtype=torch.float64, device=l_quantity.device)
    if n == 0:
        return sums
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._dense_order_quantity_kernel[grid](
        l_orderkey,
        l_quantity,
        sums,
        n,
        max_key,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return sums


def _query_core_dense_agg(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    max_key: int,
) -> torch.Tensor:
    """
    GPU tensor core path: one Triton pass atomically accumulates lineitem quantity
    into a dense order-key array. This replaces per-partition torch.unique plus
    scatter with a fused streaming read and direct indexed FP64 accumulation.
    """
    return _launch_dense_order_quantity(l_orderkey, l_quantity, max_key)


def _process_partition_dense_agg(
    df_part: cudf.DataFrame,
    quantity_threshold: float,
    dense_key_limit: int,
) -> cudf.DataFrame:
    """
    Partition cuDF wrapper: converts one lineitem partition to torch tensors,
    runs the Triton dense aggregation on the GPU, then uses cuDF only to compact
    qualifying order keys. This is intended for the benchmark's single-partition
    lineitem layout; for multi-partition inputs run_query uses a global cuDF
    groupby fallback to preserve cross-partition semantics.
    """
    if df_part.shape[0] == 0:
        return _empty_qual_orders()

    l_orderkey = torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity = torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64)

    if l_orderkey.numel() == 0:
        return _empty_qual_orders()

    max_key = int(torch.max(l_orderkey).item())
    if max_key < 0:
        return _empty_qual_orders()

    if max_key > dense_key_limit:
        grouped = (
            df_part.groupby("l_orderkey", as_index=False)
            .agg({"l_quantity": "sum"})
            .rename(columns={"l_orderkey": "o_orderkey", "l_quantity": "sum(l_quantity)"})
        )
        grouped = grouped[grouped["sum(l_quantity)"] > quantity_threshold]
        return grouped[["o_orderkey", "sum(l_quantity)"]]

    sums = _query_core_dense_agg(l_orderkey, l_quantity, max_key)

    sums_cp = cp.from_dlpack(sums)
    s = cudf.Series(sums_cp)
    q = s[s > quantity_threshold]

    if len(q) == 0:
        return _empty_qual_orders()

    out = q.reset_index()
    cols = list(out.columns)
    out = out.rename(columns={cols[0]: "o_orderkey", cols[1]: "sum(l_quantity)"})
    out["o_orderkey"] = out["o_orderkey"].astype("int64")
    out["sum(l_quantity)"] = out["sum(l_quantity)"].astype("float64")
    return out[["o_orderkey", "sum(l_quantity)"]]


def _process_partition_top(
    df_part: cudf.DataFrame,
    top_n: int,
) -> cudf.DataFrame:
    """
    Partition cuDF top-k stage: after the Triton/cudf aggregation and joins have
    reduced the row count, sort only each partition's candidates by the SQL ORDER
    BY keys and keep the local LIMIT. The final global sort in run_query sees at
    most top_n rows per partition.
    """
    if df_part.shape[0] == 0 or top_n <= 0:
        return df_part.head(0)

    df_work = df_part.reset_index(drop=True)
    return df_work.sort_values(
        ["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(top_n)


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    quantity_threshold: float = 300.0,
    output_limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_name,
            c_custkey,
            o_orderkey,
            o_orderdate,
            o_totalprice,
            sum(l_quantity)
        FROM
            customer,
            orders,
            lineitem
        WHERE
            o_orderkey IN (
                SELECT
                    l_orderkey
                FROM
                    lineitem
                GROUP BY
                    l_orderkey
                HAVING
                    sum(l_quantity) > 300)
            AND c_custkey = o_custkey
            AND o_orderkey = l_orderkey
        GROUP BY
            c_name,
            c_custkey,
            o_orderkey,
            o_orderdate,
            o_totalprice
        ORDER BY
            o_totalprice DESC,
            o_orderdate
        LIMIT 100;

    Description:
        Dask-cuDF orchestrates table pruning, joins, and the final small top-k
        reduction. For the benchmark's single lineitem partition, the hot
        lineitem GROUP BY is rewritten as a Triton dense indexed aggregation:
        one fused GPU pass reads l_orderkey/l_quantity and atomically adds FP64
        quantities into a dense order-key array, avoiding torch.unique, inverse
        indices, scatter temporaries, and a second global reduction. cuDF then
        compacts only keys whose sum exceeds the HAVING threshold. If lineitem is
        split across multiple partitions, run_query falls back to a global
        dask-cuDF groupby, which is correct for cross-partition order keys.
        After joining qualifying orders to orders/customer, each partition keeps
        local ORDER BY/LIMIT candidates and the materialized candidate set is
        globally sorted for the exact output columns.

    Params:
        quantity_threshold (float): HAVING SUM(l_quantity) threshold; SQL literal 300.
        output_limit (int): final LIMIT count; SQL literal 100.
    """
    df_lineitem = tables["lineitem"][["l_orderkey", "l_quantity"]]

    meta_qual = _empty_qual_orders()

    if getattr(df_lineitem, "npartitions", 1) == 1:
        df_qual_orders = df_lineitem.map_partitions(
            _process_partition_dense_agg,
            float(quantity_threshold),
            1_000_000_000,
            meta=meta_qual,
        )
    else:
        df_order_qty = (
            df_lineitem.groupby("l_orderkey")["l_quantity"]
            .sum()
            .reset_index()
            .rename(
                columns={
                    "l_orderkey": "o_orderkey",
                    "l_quantity": "sum(l_quantity)",
                }
            )
        )
        df_qual_orders = df_order_qty[
            df_order_qty["sum(l_quantity)"] > quantity_threshold
        ][["o_orderkey", "sum(l_quantity)"]]

    df_orders = tables["orders"][
        ["o_orderkey", "o_custkey", "o_orderdate", "o_totalprice"]
    ]
    df_customer = tables["customer"][["c_custkey", "c_name"]]

    df_joined = df_qual_orders.merge(df_orders, on="o_orderkey", how="inner")
    df_joined = df_joined.merge(
        df_customer,
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    df_result = df_joined[
        [
            "c_name",
            "c_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
            "sum(l_quantity)",
        ]
    ]

    if output_limit <= 0:
        return df_result._meta.copy()

    local_tops = df_result.map_partitions(
        _process_partition_top,
        int(output_limit),
        meta=df_result._meta,
    )

    candidates = local_tops.compute()
    if candidates.shape[0] == 0:
        return candidates.reset_index(drop=True)

    out = candidates.sort_values(
        ["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(output_limit)

    return out.reset_index(drop=True)
