import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import torch
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q15_dense_revenue_kernel(
    shipday_ptr,
    suppkey_ptr,
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements,
    start_day,
    end_day,
    dense_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipday = tl.load(shipday_ptr + offs, mask=mask, other=end_day)
    date_keep = mask & (shipday >= start_day) & (shipday < end_day)

    supp = tl.load(suppkey_ptr + offs, mask=date_keep, other=-1)
    in_range = date_keep & (supp > 0) & (supp < dense_size)

    price = tl.load(price_ptr + offs, mask=in_range, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=in_range, other=0.0)
    revenue = price * (1.0 - discount)

    tl.atomic_add(out_ptr + supp, revenue, sem="relaxed", mask=in_range)
'''


_KERNEL_MODULE: ModuleType | None = None


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them lazily on each worker."""
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path = os.path.join(tmpdir, "_q15_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q15_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> ModuleType:
    """Return the lazily loaded Triton module; module state stores only compiled kernels."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_dense_revenue_agg(
    l_shipday: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    start_day: int,
    end_day: int,
    dense_size: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU tensor level: launch one fused Triton pass over a partition.

    The kernel reads the date column for all rows, conditionally reads supplier/price/discount
    only for rows in the requested date range, computes revenue in registers, and atomically
    accumulates into a dense supplier-key revenue array. This avoids the reference plan's
    per-partition torch.unique + scatter path and removes large temporary filtered tensors.
    """
    import triton

    out = torch.zeros(dense_size, dtype=torch.float64, device=l_extendedprice.device)
    n_elements = int(l_extendedprice.numel())
    if n_elements == 0 or dense_size <= 1:
        return out

    grid = (triton.cdiv(n_elements, block_size),)
    _get_kernels()._q15_dense_revenue_kernel[grid](
        l_shipday,
        l_suppkey,
        l_extendedprice,
        l_discount,
        out,
        n_elements,
        start_day,
        end_day,
        dense_size,
        BLOCK_SIZE=block_size,
    )
    return out


def _query_core_agg(
    l_shipday: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    start_day: int,
    end_day: int,
    dense_size: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Pure GPU tensor core for partition-local aggregation.

    Runs a fused Triton scan/filter/project/aggregate kernel and returns a dense float64
    revenue vector indexed by supplier key. The dense key space is bounded by the supplier
    table's maximum key, so atomics are bounds-checked and fixed-size rather than unbounded.
    """
    return _launch_dense_revenue_agg(
        l_shipday,
        l_suppkey,
        l_extendedprice,
        l_discount,
        start_day,
        end_day,
        dense_size,
        block_size,
    )


def _process_partition_agg(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
    dense_size: int,
    block_size: int,
) -> cudf.DataFrame:
    """
    Partition cuDF level: convert one dask-cuDF partition to GPU tensors and aggregate.

    Date normalization follows the reference convention: datetime64[s] is converted to int32
    epoch days before tensor conversion. The hot aggregation itself runs in Triton and returns
    a dense revenue vector; this wrapper converts nonzero entries back to a small cuDF
    partial-revenue DataFrame for the dask-level reduction.
    """
    if len(df_part) == 0 or dense_size <= 1:
        return cudf.DataFrame(
            {
                "supplier_no": cudf.Series([], dtype="int64"),
                "total_revenue": cudf.Series([], dtype="float64"),
            }
        )

    l_shipday = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    revenue_dense = _query_core_agg(
        torch.as_tensor(l_shipday.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
        dense_size,
        block_size,
    )

    supplier_no = torch.arange(
        dense_size, dtype=torch.int64, device=revenue_dense.device
    )

    partial = cudf.DataFrame(
        {
            "supplier_no": cudf.Series(supplier_no[1:]),
            "total_revenue": cudf.Series(revenue_dense[1:]),
        }
    )
    return partial[partial["total_revenue"] != 0.0]


def _empty_result_like(df_supplier: dask_cudf.DataFrame) -> cudf.DataFrame:
    """Create an empty result with the exact projected column order and compatible dtypes."""
    meta = df_supplier[["s_suppkey", "s_name", "s_address", "s_phone"]]._meta
    result = cudf.DataFrame()
    result["s_suppkey"] = cudf.Series([], dtype=meta["s_suppkey"].dtype)
    result["s_name"] = cudf.Series([], dtype=meta["s_name"].dtype)
    result["s_address"] = cudf.Series([], dtype=meta["s_address"].dtype)
    result["s_phone"] = cudf.Series([], dtype=meta["s_phone"].dtype)
    result["total_revenue"] = cudf.Series([], dtype="float64")
    return result


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1996-01-01",
    end_date: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
        WITH revenue AS (
            SELECT
                l_suppkey AS supplier_no,
                sum(l_extendedprice * (1 - l_discount)) AS total_revenue
            FROM
                lineitem
            WHERE
                l_shipdate >= CAST('1996-01-01' AS date)
              AND l_shipdate < CAST('1996-04-01' AS date)
            GROUP BY
                supplier_no
        )
        SELECT
            s_suppkey,
            s_name,
            s_address,
            s_phone,
            total_revenue
        FROM
            supplier,
            revenue
        WHERE
            s_suppkey = supplier_no
            AND total_revenue = (
                SELECT max(total_revenue)
                FROM revenue
            )
        ORDER BY
            s_suppkey;

    Description:
        dask-cuDF orchestrates table projection, partition mapping, the optional global
        reduction of partition partials, and the final supplier lookup. Each lineitem
        partition is handled by `_process_partition_agg`, which converts cuDF columns to
        GPU tensors and calls a fused Triton kernel. The kernel performs date filtering,
        revenue projection, and supplier-key accumulation in one pass into a bounded dense
        float64 revenue array. This is faster than the reference Torch plan because it avoids
        constructing filtered tensors, `torch.unique`, inverse indices, and scatter temporaries
        on the large lineitem hot path. The materialized revenue table is small relative to the
        fact table and is computed once inside the call, avoiding duplicate lineitem scans for
        max-revenue selection and final joining.

    Params:
        start_date (str): inclusive lower shipdate bound.
        end_date (str): exclusive upper shipdate bound.
    """
    start_day = int(pd.Timestamp(start_date).value // 86_400_000_000_000)
    end_day = int(pd.Timestamp(end_date).value // 86_400_000_000_000)

    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    max_suppkey_obj: Any = df_supplier["s_suppkey"].max().compute()
    max_suppkey = int(max_suppkey_obj)
    dense_size = max_suppkey + 1
    block_size = 1024

    meta_revenue = cudf.DataFrame(
        {
            "supplier_no": cudf.Series([], dtype="int64"),
            "total_revenue": cudf.Series([], dtype="float64"),
        }
    )

    partials = df_lineitem[
        ["l_shipdate", "l_suppkey", "l_extendedprice", "l_discount"]
    ].map_partitions(
        _process_partition_agg,
        start_day,
        end_day,
        dense_size,
        block_size,
        meta=meta_revenue,
    )

    if getattr(df_lineitem, "npartitions", 2) == 1:
        revenue_df = partials.compute()
    else:
        revenue_df = (
            partials.groupby("supplier_no")["total_revenue"].sum().reset_index().compute()
        )

    if len(revenue_df) == 0:
        return _empty_result_like(df_supplier)

    max_revenue = float(revenue_df["total_revenue"].max())
    winning_revenue = revenue_df[revenue_df["total_revenue"] == max_revenue][
        ["supplier_no", "total_revenue"]
    ]

    if len(winning_revenue) == 0:
        return _empty_result_like(df_supplier)

    winning_keys = [
        int(x) for x in winning_revenue["supplier_no"].to_pandas().tolist()
    ]

    supplier_winners = df_supplier[
        ["s_suppkey", "s_name", "s_address", "s_phone"]
    ][
        df_supplier["s_suppkey"].isin(winning_keys)
    ].compute()

    joined = supplier_winners.merge(
        winning_revenue,
        left_on="s_suppkey",
        right_on="supplier_no",
        how="inner",
    )

    result = joined[
        ["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]
    ]
    return result.sort_values("s_suppkey").reset_index(drop=True)
