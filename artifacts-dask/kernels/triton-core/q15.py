import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q15_revenue_by_supp_kernel(
    l_shipday_ptr,
    l_suppkey_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    out_ptr,
    n_elements,
    start_day,
    end_day,
    n_buckets,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipday = tl.load(l_shipday_ptr + offs, mask=mask, other=end_day)
    keep = mask & (shipday >= start_day) & (shipday < end_day)

    supp = tl.load(l_suppkey_ptr + offs, mask=keep, other=0)
    in_bounds = keep & (supp > 0) & (supp < n_buckets)

    price = tl.load(l_extendedprice_ptr + offs, mask=in_bounds, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=in_bounds, other=0.0)
    revenue = price * (1.0 - discount)

    tl.atomic_add(out_ptr + supp, revenue, sem="relaxed", mask=in_bounds)
'''


_KERNEL_MODULE: object | None = None
_SUPPLIER_BUCKET_COUNT: int = 1_000_001
_BLOCK_SIZE: int = 256


def _load_kernels() -> object:
    """Writes Triton JIT source to a real file and imports it on the dask worker."""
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


def _get_kernels() -> object:
    """Lazy-load the on-disk Triton module; cached state is only compiled code."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_revenue_by_supp(
    l_shipday: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor hot path: one Triton pass filters ship dates, conditionally loads price
    and discount, computes revenue in registers, and atomically accumulates into the
    fixed TPC-H supplier-key domain. This avoids the reference's mask compaction,
    sorted unique inverse construction, and scatter-add temporaries.
    """
    n = int(l_shipday.numel())
    device = l_extendedprice.device
    if n == 0:
        return (
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.float64, device=device),
        )

    dense_sums = torch.zeros((_SUPPLIER_BUCKET_COUNT,), dtype=torch.float64, device=device)
    grid = ((n + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)

    _get_kernels()._q15_revenue_by_supp_kernel[grid](
        l_shipday,
        l_suppkey,
        l_extendedprice,
        l_discount,
        dense_sums,
        n,
        start_day,
        end_day,
        _SUPPLIER_BUCKET_COUNT,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=4,
    )

    keys = torch.nonzero(dense_sums != 0.0, as_tuple=False).reshape(-1).to(torch.int64)
    sums = dense_sums[keys].to(torch.float64)
    return keys, sums


def _query_core_agg(
    l_shipday: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs inside each eager cuDF partition on GPU tensors. The numeric scan and
    partition-local supplier aggregation are fused in Triton, reducing intermediate
    tensor allocation and HBM traffic versus the Torch mask/unique/scatter sequence.
    """
    return _launch_revenue_by_supp(
        l_shipday,
        l_suppkey,
        l_extendedprice,
        l_discount,
        start_day,
        end_day,
    )


def _process_partition_agg(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    """
    Partition cuDF wrapper: converts the dask-cuDF partition columns to GPU tensors,
    calls the Triton-backed tensor core, and returns a small cuDF partial aggregate.
    """
    l_shipday = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    supplier_no, total_revenue = _query_core_agg(
        torch.as_tensor(l_shipday.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "supplier_no": cudf.Series(supplier_no),
            "total_revenue": cudf.Series(total_revenue),
        }
    )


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
        Dask orchestrates column pruning and partition execution. Each lineitem
        partition is converted from cuDF columns to GPU tensors and aggregated by the
        Triton fused core. The global revenue table is materialized once per call
        (small: one row per supplier), then the max supplier key(s) are used to filter
        supplier and form the final cuDF result. Materializing this small intermediate
        avoids recomputing the full lineitem scan for both the max subquery and the
        final join.

    Params:
        start_date (str): inclusive lower shipdate bound.
        end_date (str): exclusive upper shipdate bound.
    """
    start_day = int(pd.Timestamp(start_date).value // 86_400_000_000_000)
    end_day = int(pd.Timestamp(end_date).value // 86_400_000_000_000)

    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    meta_revenue = cudf.DataFrame(
        {
            "supplier_no": cudf.Series(dtype="int64"),
            "total_revenue": cudf.Series(dtype="float64"),
        }
    )

    partials = df_lineitem[
        ["l_shipdate", "l_suppkey", "l_extendedprice", "l_discount"]
    ].map_partitions(
        _process_partition_agg,
        start_day,
        end_day,
        meta=meta_revenue,
    )

    revenue = partials.groupby("supplier_no")["total_revenue"].sum().reset_index()
    revenue_df = revenue.compute()

    max_revenue = revenue_df["total_revenue"].max()
    winning_revenue = revenue_df[revenue_df["total_revenue"] == max_revenue][
        ["supplier_no", "total_revenue"]
    ]

    winner_keys = winning_revenue["supplier_no"].to_pandas().tolist()

    supplier_cols = ["s_suppkey", "s_name", "s_address", "s_phone"]
    supplier_winners = df_supplier[
        df_supplier["s_suppkey"].isin(winner_keys)
    ][supplier_cols].compute()

    result = supplier_winners.merge(
        winning_revenue,
        left_on="s_suppkey",
        right_on="supplier_no",
        how="inner",
    )

    result = result[["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]]
    return result.sort_values("s_suppkey").reset_index(drop=True)
