import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q14_kernel(
    shipdate_ptr,
    price_ptr,
    discount_ptr,
    promo_ptr,
    out_ptr,
    start_day,
    end_day,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=end_day)
    in_window = mask & (shipdate >= start_day) & (shipdate < end_day)

    price = tl.load(price_ptr + offs, mask=in_window, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=in_window, other=0.0)
    promo = tl.load(promo_ptr + offs, mask=in_window, other=0)

    revenue = price * (1.0 - discount)
    total_vals = tl.where(in_window, revenue, 0.0)
    promo_vals = tl.where(in_window & (promo != 0), revenue, 0.0)

    total_sum = tl.sum(total_vals, axis=0)
    promo_sum = tl.sum(promo_vals, axis=0)

    tl.atomic_add(out_ptr + 0, promo_sum, sem="relaxed")
    tl.atomic_add(out_ptr + 1, total_sum, sem="relaxed")
'''


_KERNEL_MODULE = None


def _load_kernels() -> object:
    """Write Triton kernels to a real Python file and import them for worker-safe JIT."""
    tmpdir = tempfile.mkdtemp(prefix="q14_triton_")
    path = os.path.join(tmpdir, "_q14_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q14_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> object:
    """Lazy-load the on-disk Triton module; only compiled kernels are cached, never data/results."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_q14_kernel(
    l_shipdate_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    p_is_promo: torch.Tensor,
    start_day: int,
    end_day: int,
    block_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs on GPU tensors. A single Triton pass fuses date filtering, revenue projection,
    promo predicate, and both FP64 reductions, avoiding the multiple temporary tensors
    created by the eager Torch hot path.
    """
    n_elements = int(l_extendedprice.numel())
    out = torch.zeros(2, dtype=torch.float64, device=l_extendedprice.device)

    if n_elements == 0:
        return out[0], out[1]

    grid = (triton.cdiv(n_elements, block_size),)
    _get_kernels()._q14_kernel[grid](
        l_shipdate_day,
        l_extendedprice,
        l_discount,
        p_is_promo,
        out,
        int(start_day),
        int(end_day),
        n_elements,
        BLOCK_SIZE=block_size,
    )
    return out[0], out[1]


def _query_core(
    l_shipdate_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    p_is_promo: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for TPC-H Q14. The partition wrapper supplies 1D Torch tensors;
    this function launches one fused Triton reduction kernel that computes promo and
    total revenue in FP64 without materializing boolean masks or revenue temporaries.
    """
    return _launch_q14_kernel(
        l_shipdate_day,
        l_extendedprice,
        l_discount,
        p_is_promo,
        start_day,
        end_day,
    )


def _process_partition(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    ship_day = (df_part["l_shipdate"].astype("int64") // 86400).astype("int32")

    promo_sum, total_sum = _query_core(
        torch.as_tensor(ship_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["p_is_promo"].to_cupy(), dtype=torch.int8),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "promo_sum": cudf.Series([float(promo_sum.item())], dtype="float64"),
            "total_sum": cudf.Series([float(total_sum.item())], dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1995-09-01",
    end_date: str = "1995-10-01",
    promo_prefix: str = "PROMO",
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
        Computes TPC-H Q14 promo revenue. The lineitem table is date-filtered lazily in
        dask-cudf, the part table is projected to a compact integer promo flag, and the
        join is performed lazily in dask-cudf. Each joined partition is then reduced in
        Torch to two local sums: promotional revenue and total revenue. The small partial
        sums are globally reduced in dask-cudf and converted to the final Python float.

    Params:
        start_date (str): inclusive lower bound for l_shipdate.
        end_date (str): exclusive upper bound for l_shipdate.
        promo_prefix (str): prefix implementing SQL LIKE 'PROMO%'.
    """
    start_day = int(pd.to_datetime(start_date).timestamp() // 86400)
    end_day = int(pd.to_datetime(end_date).timestamp() // 86400)

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    df_lineitem = df_lineitem[
        (df_lineitem["l_shipdate"] >= start_ts) & (df_lineitem["l_shipdate"] < end_ts)
    ][
        ["l_partkey", "l_shipdate", "l_extendedprice", "l_discount"]
    ]

    df_part_flags = df_part[["p_partkey", "p_type"]].assign(
        p_is_promo=df_part["p_type"].str.startswith(promo_prefix).astype("int8")
    )[["p_partkey", "p_is_promo"]]

    joined = df_lineitem.merge(
        df_part_flags,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )[["l_shipdate", "l_extendedprice", "l_discount", "p_is_promo"]]

    meta = cudf.DataFrame(
        {
            "promo_sum": cudf.Series(dtype="float64"),
            "total_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition,
        start_day,
        end_day,
        meta=meta,
    )

    totals = partials[["promo_sum", "total_sum"]].sum().compute()
    promo_sum = float(totals.loc["promo_sum"])
    total_sum = float(totals.loc["total_sum"])

    if total_sum == 0.0:
        return float("nan")

    return float(100.00 * promo_sum / total_sum)
