import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import torch
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q5_group_region_sum_kernel(
    nation_ptr,
    price_ptr,
    discount_ptr,
    key_ptr,
    sum_ptr,
    n_elements,
    N_KEYS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    nation = tl.load(nation_ptr + offs, mask=mask, other=-1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    revenue = price * (1.0 - discount)

    for i in tl.static_range(0, N_KEYS):
        key = tl.load(key_ptr + i)
        keep = mask & (nation == key)
        partial_sum = tl.sum(tl.where(keep, revenue, 0.0))
        tl.atomic_add(sum_ptr + i, partial_sum, sem="relaxed")
'''


_KERNEL_MODULE: ModuleType | None = None


def _load_kernels() -> ModuleType:
    """Write Triton kernel source to disk and import it from a real Python file."""
    tmpdir = tempfile.mkdtemp(prefix="q5_triton_")
    path = os.path.join(tmpdir, "_q5_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q5_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create q5 Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> ModuleType:
    """Lazily load Triton kernels; only compiled code handles are kept globally."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _query_core_region_agg(
    nation_key: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    nation_keys: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor layer.

    Runs a fixed-shape Triton kernel over the final joined partition. The SQL
    equality predicate has been pushed into the dask-cuDF composite join, so the
    kernel only scans nation id, price, and discount, computes revenue in
    registers, and reduces into the small selected nation-key set.
    """
    import triton

    device = l_extendedprice.device
    keys = torch.tensor(nation_keys, dtype=torch.int64, device=device)
    sums = torch.zeros((len(nation_keys),), dtype=torch.float64, device=device)
    n = int(l_extendedprice.numel())

    if n == 0 or len(nation_keys) == 0:
        return keys, sums

    block_size = 1024
    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._q5_group_region_sum_kernel[grid](
        nation_key,
        l_extendedprice,
        l_discount,
        keys,
        sums,
        n,
        N_KEYS=len(nation_keys),
        BLOCK_SIZE=block_size,
        num_warps=4,
        num_stages=2,
    )
    return keys, sums


def _process_partition_region_agg(
    df_part: cudf.DataFrame,
    nation_keys: tuple[int, ...],
) -> cudf.DataFrame:
    """
    Partition cuDF layer.

    dask-cuDF supplies one already-joined partition. This wrapper converts the
    three required columns to GPU tensors, calls the fused Triton reducer, and
    returns tiny per-nation partial sums for the final small eager reduction.
    """
    if len(nation_keys) == 0:
        return cudf.DataFrame(
            {
                "n_nationkey": cudf.Series([], dtype="int64"),
                "revenue_sum": cudf.Series([], dtype="float64"),
            }
        )

    if len(df_part) == 0:
        return cudf.DataFrame(
            {
                "n_nationkey": cudf.Series([], dtype="int64"),
                "revenue_sum": cudf.Series([], dtype="float64"),
            }
        )

    keys, sums = _query_core_region_agg(
        torch.as_tensor(df_part["join_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        nation_keys,
    )

    return cudf.DataFrame(
        {
            "n_nationkey": cudf.Series(keys),
            "revenue_sum": cudf.Series(sums),
        }
    )


def _empty_result(nation_names: cudf.DataFrame) -> cudf.DataFrame:
    """Return an empty cudf result with the exact SQL projection columns."""
    out = nation_names[["n_name"]].head(0).copy()
    out["revenue"] = cudf.Series([], dtype="float64")
    return out[["n_name", "revenue"]]


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    region_name: str = "ASIA",
    start_date: str = "1994-01-01",
    end_date: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            n_name,
            sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM
            customer,
            orders,
            lineitem,
            supplier,
            nation,
            region
        WHERE
            c_custkey = o_custkey
            AND l_orderkey = o_orderkey
            AND l_suppkey = s_suppkey
            AND c_nationkey = s_nationkey
            AND s_nationkey = n_nationkey
            AND n_regionkey = r_regionkey
            AND r_name = 'ASIA'
            AND o_orderdate >= CAST('1994-01-01' AS date)
            AND o_orderdate < CAST('1995-01-01' AS date)
        GROUP BY
            n_name
        ORDER BY
            revenue DESC;

    Description:
        dask-cuDF orchestrates lazy column pruning, date filtering, and joins.
        The tiny region/nation dimension path is computed once per call to get
        selected nation ids and output names. Customer and supplier are
        filtered to those ids before large joins, and c_nationkey = s_nationkey
        is pushed into a composite dask-cuDF join on (suppkey, nationkey). Each
        resulting partition is aggregated by one fused Triton scan that computes
        l_extendedprice * (1 - l_discount) and sums directly into the fixed
        nation-key set. The final reduce is over only a few rows per partition
        and is done eagerly after materializing those small partials, avoiding
        an extra dask groupby task graph on the hot timed path.

    Params:
        tables (dict[str, dask_cudf.DataFrame]): Lazy TPC-H tables.
        region_name (str): Region name predicate, default 'ASIA'.
        start_date (str): Inclusive order date lower bound.
        end_date (str): Exclusive order date upper bound.
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    df_region_filtered = tables["region"][["r_regionkey", "r_name"]]
    df_region_filtered = df_region_filtered[df_region_filtered["r_name"] == region_name][
        ["r_regionkey"]
    ]

    nation_names = tables["nation"][["n_nationkey", "n_regionkey", "n_name"]].merge(
        df_region_filtered,
        left_on="n_regionkey",
        right_on="r_regionkey",
    )[["n_nationkey", "n_name"]].compute()

    if len(nation_names) == 0:
        return _empty_result(nation_names)

    nation_keys_tuple = tuple(
        int(x) for x in nation_names["n_nationkey"].to_pandas().tolist()
    )
    nation_key_list = list(nation_keys_tuple)

    df_customer_filtered = tables["customer"][["c_custkey", "c_nationkey"]]
    df_customer_filtered = df_customer_filtered[
        df_customer_filtered["c_nationkey"].isin(nation_key_list)
    ].rename(columns={"c_nationkey": "join_nationkey"})[
        ["c_custkey", "join_nationkey"]
    ]

    df_orders = tables["orders"][["o_orderkey", "o_custkey", "o_orderdate"]]
    df_orders_filtered = df_orders[
        (df_orders["o_orderdate"] >= start_ts) & (df_orders["o_orderdate"] < end_ts)
    ][["o_orderkey", "o_custkey"]]

    df_order_customer = df_orders_filtered.merge(
        df_customer_filtered,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "join_nationkey"]]

    df_supplier_filtered = tables["supplier"][["s_suppkey", "s_nationkey"]]
    df_supplier_filtered = df_supplier_filtered[
        df_supplier_filtered["s_nationkey"].isin(nation_key_list)
    ].rename(columns={"s_nationkey": "join_nationkey"})[
        ["s_suppkey", "join_nationkey"]
    ]

    df_lineitem = tables["lineitem"][
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    df_joined = df_lineitem.merge(
        df_order_customer,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[["l_suppkey", "join_nationkey", "l_extendedprice", "l_discount"]]

    df_joined = df_joined.merge(
        df_supplier_filtered,
        left_on=["l_suppkey", "join_nationkey"],
        right_on=["s_suppkey", "join_nationkey"],
    )[["join_nationkey", "l_extendedprice", "l_discount"]]

    meta_partials = cudf.DataFrame(
        {
            "n_nationkey": cudf.Series(dtype="int64"),
            "revenue_sum": cudf.Series(dtype="float64"),
        }
    )

    partials = df_joined.map_partitions(
        _process_partition_region_agg,
        nation_keys_tuple,
        meta=meta_partials,
    ).compute()

    if len(partials) == 0:
        return _empty_result(nation_names)

    revenue_by_nation = (
        partials.groupby("n_nationkey")["revenue_sum"]
        .sum()
        .reset_index()
        .rename(columns={"revenue_sum": "revenue"})
    )
    revenue_by_nation = revenue_by_nation[revenue_by_nation["revenue"] != 0.0]

    result = nation_names.merge(
        revenue_by_nation,
        on="n_nationkey",
        how="inner",
    )[["n_name", "revenue"]]

    return result.sort_values("revenue", ascending=False).reset_index(drop=True)
