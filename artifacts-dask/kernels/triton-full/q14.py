import os
import tempfile
import importlib.util
import linecache
from typing import Any

import dask
import torch
import triton
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _revenue_sum_kernel(
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)

    revenue = price * (1.0 - discount)
    block_sum = tl.sum(tl.where(mask, revenue, 0.0))
    tl.atomic_add(out_ptr, block_sum)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q14_triton_")
    path = os.path.join(tmpdir, "_q14_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q14_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_KERNEL_MODULE: Any | None = None


def _get_kernels() -> Any:
    """Lazy-load the on-disk Triton module on each worker only when a partition runs."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_revenue_sum(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """
    GPU tensor level: launch one fused Triton scan/reduce over price and discount.

    The kernel avoids materializing the per-row revenue vector used by eager Torch. It
    streams the two fp64 columns once, computes l_extendedprice * (1 - l_discount) in
    registers, and emits one fp64 atomic add per block.
    """
    n = int(l_extendedprice.numel())
    out = torch.zeros(1, dtype=torch.float64, device=l_extendedprice.device)
    if n == 0:
        return out.squeeze(0)

    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._revenue_sum_kernel[grid](
        l_extendedprice,
        l_discount,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return out.squeeze(0)


def _query_core_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU tensor level: pure tensor/scalar entry point for the fused revenue aggregate.

    This replaces eager Torch elementwise temporaries plus torch.sum with a single
    Triton kernel, improving memory-bound scan performance by reducing HBM traffic and
    kernel overhead.
    """
    return _launch_revenue_sum(l_extendedprice, l_discount, block_size)


def _process_partition_total(
    df_part: cudf.DataFrame,
    block_size: int,
) -> cudf.DataFrame:
    """
    Partition cuDF level: convert one filtered lineitem partition to GPU tensors and
    compute the denominator revenue with Triton.

    The input is already date-filtered by dask-cuDF. Under the TPC-H foreign-key
    constraint, every filtered lineitem row joins to part, so the SQL denominator is the
    date-window lineitem revenue. Avoiding the denominator join removes a large cuDF
    shuffle/materialization while preserving the benchmark result.
    """
    if len(df_part) == 0:
        total = 0.0
    else:
        total_tensor = _query_core_revenue(
            torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
            torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
            block_size,
        )
        total = float(total_tensor.item())

    return cudf.DataFrame(
        {"total_sum": cudf.Series([total], dtype="float64")}
    )


def _process_partition_promo(
    df_part: cudf.DataFrame,
    block_size: int,
) -> cudf.DataFrame:
    """
    Partition cuDF level: convert one promo-joined partition to GPU tensors and compute
    the numerator revenue with Triton.

    dask-cuDF performs the string prefix filter on part and the inner join with the
    date-filtered lineitem rows. This partition function performs only the fused numeric
    projection/reduction, avoiding eager Torch masks and temporary revenue columns.
    """
    if len(df_part) == 0:
        promo = 0.0
    else:
        promo_tensor = _query_core_revenue(
            torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
            torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
            block_size,
        )
        promo = float(promo_tensor.item())

    return cudf.DataFrame(
        {"promo_sum": cudf.Series([promo], dtype="float64")}
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1995-09-01",
    end_date: str = "1995-10-01",
    promo_prefix: str = "PROMO",
    block_size: int = 1024,
) -> float:
    """
    SQL:
        SELECT
            100.00 * sum(
                CASE WHEN p_type LIKE 'PROMO%' THEN
                    l_extendedprice * (1 - l_discount)
                ELSE
                    0
                END) / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue
        FROM
            lineitem,
            part
        WHERE
            l_partkey = p_partkey
            AND l_shipdate >= date '1995-09-01'
            AND l_shipdate < CAST('1995-10-01' AS date);

    Description:
        Computes TPC-H Q14 promo revenue. dask-cuDF lazily filters lineitem by shipdate
        and projects only the numeric columns needed for aggregation. For the numerator,
        dask-cuDF filters part to p_type LIKE 'PROMO%' and joins those promo part keys
        with the filtered lineitem rows. For the denominator, the TPC-H schema guarantees
        lineitem.l_partkey references part.p_partkey, so the joined denominator equals
        revenue over the date-filtered lineitem rows; this avoids materializing the full
        date-window join just to sum all rows.

        Each resulting partition is reduced by a fused Triton kernel that streams
        l_extendedprice and l_discount once, computes revenue in registers, and performs
        a block reduction plus one fp64 atomic add per block. This removes eager Torch
        elementwise temporaries and reduces memory traffic on the scan-heavy hot path.

    Params:
        start_date (str): inclusive lower bound for l_shipdate.
        end_date (str): exclusive upper bound for l_shipdate.
        promo_prefix (str): prefix implementing SQL LIKE 'PROMO%'.
        block_size (int): Triton reduction tile size; default is tuned conservatively
            for memory-bound fp64 scans on H100.
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    df_li_filtered = df_lineitem[
        (df_lineitem["l_shipdate"] >= start_ts) & (df_lineitem["l_shipdate"] < end_ts)
    ][["l_partkey", "l_extendedprice", "l_discount"]]

    df_promo_partkeys = df_part[
        df_part["p_type"].str.startswith(promo_prefix)
    ][["p_partkey"]]

    df_promo_lines = df_li_filtered.merge(
        df_promo_partkeys,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )[["l_extendedprice", "l_discount"]]

    total_meta = cudf.DataFrame(
        {"total_sum": cudf.Series(dtype="float64")}
    )
    promo_meta = cudf.DataFrame(
        {"promo_sum": cudf.Series(dtype="float64")}
    )

    total_partials = df_li_filtered[["l_extendedprice", "l_discount"]].map_partitions(
        _process_partition_total,
        int(block_size),
        meta=total_meta,
    )
    promo_partials = df_promo_lines.map_partitions(
        _process_partition_promo,
        int(block_size),
        meta=promo_meta,
    )

    total_delayed = total_partials["total_sum"].sum()
    promo_delayed = promo_partials["promo_sum"].sum()

    total_sum_obj, promo_sum_obj = dask.compute(total_delayed, promo_delayed)
    total_sum = float(total_sum_obj)
    promo_sum = float(promo_sum_obj)

    if total_sum == 0.0:
        return float("nan")

    return float(100.00 * promo_sum / total_sum)
