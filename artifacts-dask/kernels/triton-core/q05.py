import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q5_placeholder_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    tl.store(x_ptr + offs, x, mask=mask)
'''


_KERNEL_MODULE = None


def _load_kernels() -> Any:
    """Write Triton source to a real on-disk module and import it lazily on workers."""
    tmpdir = tempfile.mkdtemp(prefix="q5_triton_")
    path = os.path.join(tmpdir, "_q5_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q5_triton_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to import Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    """Return lazily loaded Triton kernel handles; no query data or results are cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _query_core_orders(
    o_orderkey: torch.Tensor,
    o_custkey: torch.Tensor,
    o_order_day: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor stage for order filtering.

    Runs inside an eager cuDF partition after datetime normalization to int32 epoch days.
    The predicate and compacting projection stay on GPU tensors, preserving reference row
    order and output dtypes.
    """
    keep = (o_order_day >= start_day) & (o_order_day < end_day)
    return o_orderkey[keep], o_custkey[keep]


def _process_partition_orders(
    df_part: cudf.DataFrame,
    start_day: int,
    end_day: int,
) -> cudf.DataFrame:
    o_order_day = (df_part["o_orderdate"].astype("int64") // 86400).astype("int32")

    o_orderkey, o_custkey = _query_core_orders(
        torch.as_tensor(df_part["o_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["o_custkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(o_order_day.to_cupy(), dtype=torch.int32),
        start_day,
        end_day,
    )

    return cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(o_orderkey),
            "o_custkey": cudf.Series(o_custkey),
        }
    )


def _query_core_agg(
    n_nationkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor stage for partition-local revenue aggregation.

    Runs after Dask/cuDF joins have produced joined partition columns. Revenue is computed
    in float64 on GPU tensors and grouped with the same sorted-key semantics as the
    reference implementation.
    """
    revenue = l_extendedprice * (1.0 - l_discount)

    keys, inverse = torch.unique(n_nationkey, return_inverse=True)
    sums = torch.zeros(keys.shape[0], dtype=torch.float64, device=revenue.device)
    sums.scatter_add_(0, inverse, revenue)

    return keys, sums


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    keys, sums = _query_core_agg(
        torch.as_tensor(df_part["s_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
    )

    return cudf.DataFrame(
        {
            "n_nationkey": cudf.Series(keys),
            "revenue_sum": cudf.Series(sums),
        }
    )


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
        Implements the TPC-H Q5-style revenue query. Dask/cuDF orchestrates lazy scans,
        filters, and joins. The small region/nation dimension is materialized first, then
        its nation-key set is used to filter both customer and supplier before the large
        fact joins. This preserves SQL semantics but reduces the major lineitem/order join
        input substantially. Revenue projection and final groupby run on GPU through
        dask-cuDF, avoiding a large per-partition unique/scatter temporary on the joined
        rows. No query result or input-derived intermediate is cached across calls.

    Params:
        region_name (str): Region name predicate, default 'ASIA'.
        start_date (str): Inclusive order date lower bound.
        end_date (str): Exclusive order date upper bound.
    """
    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)

    df_customer = tables["customer"][["c_custkey", "c_nationkey"]].astype(
        {
            "c_custkey": "int64",
            "c_nationkey": "int64",
        }
    )

    df_orders = tables["orders"][["o_orderkey", "o_custkey", "o_orderdate"]]

    df_lineitem = tables["lineitem"][
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ].astype(
        {
            "l_orderkey": "int64",
            "l_suppkey": "int64",
            "l_extendedprice": "float64",
            "l_discount": "float64",
        }
    )

    df_supplier = tables["supplier"][["s_suppkey", "s_nationkey"]].astype(
        {
            "s_suppkey": "int64",
            "s_nationkey": "int64",
        }
    )

    df_nation = tables["nation"][["n_nationkey", "n_regionkey", "n_name"]].astype(
        {
            "n_nationkey": "int64",
            "n_regionkey": "int64",
        }
    )

    df_region = tables["region"][["r_regionkey", "r_name"]].astype(
        {
            "r_regionkey": "int64",
        }
    )

    df_region_filtered = df_region[df_region["r_name"] == region_name][["r_regionkey"]]

    nation_names = (
        df_nation.merge(
            df_region_filtered,
            left_on="n_regionkey",
            right_on="r_regionkey",
        )[["n_nationkey", "n_name"]]
        .compute()
    )

    if len(nation_names) == 0:
        return cudf.DataFrame(
            {
                "n_name": cudf.Series([], dtype="str"),
                "revenue": cudf.Series([], dtype="float64"),
            }
        )

    nation_key_values = [int(x) for x in nation_names["n_nationkey"].to_pandas().tolist()]

    df_customer_filtered = df_customer[
        df_customer["c_nationkey"].isin(nation_key_values)
    ][["c_custkey", "c_nationkey"]]

    df_supplier_filtered = df_supplier[
        df_supplier["s_nationkey"].isin(nation_key_values)
    ][["s_suppkey", "s_nationkey"]]

    df_orders_filtered = df_orders[
        (df_orders["o_orderdate"] >= start_ts) & (df_orders["o_orderdate"] < end_ts)
    ][["o_orderkey", "o_custkey"]].astype(
        {
            "o_orderkey": "int64",
            "o_custkey": "int64",
        }
    )

    df_order_customer = df_orders_filtered.merge(
        df_customer_filtered,
        left_on="o_custkey",
        right_on="c_custkey",
    )[["o_orderkey", "c_nationkey"]]

    df_joined = df_lineitem.merge(
        df_order_customer,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[
        [
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "c_nationkey",
        ]
    ]

    df_joined = df_joined.merge(
        df_supplier_filtered,
        left_on="l_suppkey",
        right_on="s_suppkey",
    )

    df_joined = df_joined[df_joined["c_nationkey"] == df_joined["s_nationkey"]][
        ["s_nationkey", "l_extendedprice", "l_discount"]
    ]

    df_revenue = df_joined.assign(
        revenue=df_joined["l_extendedprice"] * (1.0 - df_joined["l_discount"])
    )[["s_nationkey", "revenue"]].rename(columns={"s_nationkey": "n_nationkey"})

    revenue_by_nation = (
        df_revenue.groupby("n_nationkey")["revenue"]
        .sum()
        .compute()
        .reset_index()
    )

    result = nation_names.merge(
        revenue_by_nation,
        on="n_nationkey",
        how="inner",
    )[["n_name", "revenue"]]

    return result.sort_values("revenue", ascending=False).reset_index(drop=True)
