import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q9_touch_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(x_ptr + offs, x, mask=mask)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real on-disk module and import them lazily."""
    tmpdir = tempfile.mkdtemp(prefix="q9_triton_")
    path = os.path.join(tmpdir, "_q9_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q9_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_KERNEL_MODULE: Any = None


def _get_kernels() -> Any:
    """Return lazily-loaded Triton kernels; only compiled handles are kept as state."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _epoch_day_to_year(epoch_day: torch.Tensor) -> torch.Tensor:
    """
    GPU tensor layer: vectorized proleptic Gregorian conversion from epoch days to
    calendar years. It runs on Torch GPU tensors inside each joined partition.
    """
    z = epoch_day.to(torch.int64) + 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    month = mp + 3 - 12 * (mp // 10)
    year = y + (month <= 2).to(torch.int64)
    return year.to(torch.int32)


def _query_core_agg(
    order_day: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pure GPU tensor core for one partition. It computes the SQL projection
    `extract(year)` and FP64 profit expression on device tensors; dask/cuDF stay
    outside this tensor-only region.
    """
    o_year = _epoch_day_to_year(order_day)
    amount = l_extendedprice * (1.0 - l_discount) - ps_supplycost * l_quantity
    return o_year, amount


def _process_partition_agg(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF layer: receives an already-joined GPU partition, converts only
    the numeric/date columns needed by the projection to Torch GPU tensor views,
    runs the tensor projection, then uses cuDF for the variable-key local GROUP BY.
    """
    if df_part.shape[0] == 0:
        return cudf.DataFrame(
            {
                "nation": cudf.Series(dtype="object"),
                "o_year": cudf.Series(dtype="int32"),
                "sum_profit": cudf.Series(dtype="float64"),
            }
        )

    df_work = df_part.reset_index(drop=True)
    order_day = (df_work["o_orderdate"].astype("int64") // 86400).astype("int32")

    o_year_t, amount_t = _query_core_agg(
        torch.as_tensor(order_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(df_work["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["l_discount"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["ps_supplycost"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["l_quantity"].to_cupy(), dtype=torch.float64),
    )

    local = cudf.DataFrame(
        {
            "nation": df_work["n_name"],
            "o_year": cudf.Series(o_year_t),
            "amount": cudf.Series(amount_t),
        }
    )

    out = (
        local.groupby(["nation", "o_year"], as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "sum_profit"})
    )
    return out


def _empty_result() -> cudf.DataFrame:
    """Construct an empty result with the exact output columns and dtypes."""
    return cudf.DataFrame(
        {
            "nation": cudf.Series(dtype="object"),
            "o_year": cudf.Series(dtype="int32"),
            "sum_profit": cudf.Series(dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    part_name_substr: str = "green",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            nation,
            o_year,
            sum(amount) AS sum_profit
        FROM (
            SELECT
                n_name AS nation,
                extract(year FROM o_orderdate) AS o_year,
                l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
            FROM
                part,
                supplier,
                lineitem,
                partsupp,
                orders,
                nation
            WHERE
                s_suppkey = l_suppkey
                AND ps_suppkey = l_suppkey
                AND ps_partkey = l_partkey
                AND p_partkey = l_partkey
                AND o_orderkey = l_orderkey
                AND s_nationkey = n_nationkey
                AND p_name LIKE '%green%') AS profit
        GROUP BY
            nation,
            o_year
        ORDER BY
            nation,
            o_year DESC;

    Description:
        Dask-cuDF performs the lazy relational pipeline, but the selected part keys
        are first materialized as a compact GPU Series and used as membership
        filters on both lineitem and partsupp. This replaces the large lineitem-part
        hash join with a cheaper semi-filter and reduces partsupp before the
        composite partsupp join. Each joined partition then runs `_process_partition_agg`:
        cuDF keeps partition buffers on GPU, Torch views feed the tensor projection,
        and cuDF performs only the variable-key local aggregation. The small partial
        aggregates are reduced by dask-cuDF and sorted to match the SQL result.

    Params:
        part_name_substr (str): substring literal from p_name LIKE '%green%'.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    part_keys = df_part[
        df_part["p_name"].str.contains(part_name_substr, regex=False)
    ]["p_partkey"].compute()

    if int(part_keys.size) == 0:
        return _empty_result()

    df_lineitem_pruned = df_lineitem[
        [
            "l_orderkey",
            "l_partkey",
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
        ]
    ]
    df_lineitem_filtered = df_lineitem_pruned[
        df_lineitem_pruned["l_partkey"].isin(part_keys)
    ]

    df_partsupp_pruned = df_partsupp[
        ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    ]
    df_partsupp_filtered = df_partsupp_pruned[
        df_partsupp_pruned["ps_partkey"].isin(part_keys)
    ]

    df_orders_pruned = df_orders[
        ["o_orderkey", "o_orderdate"]
    ]

    df_supplier_pruned = df_supplier[
        ["s_suppkey", "s_nationkey"]
    ]

    df_nation_pruned = df_nation[
        ["n_nationkey", "n_name"]
    ]

    joined = df_lineitem_filtered.merge(
        df_partsupp_filtered,
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )

    joined = joined.merge(
        df_orders_pruned,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    joined = joined.merge(
        df_supplier_pruned,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )

    joined = joined.merge(
        df_nation_pruned,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )[
        [
            "n_name",
            "o_orderdate",
            "l_extendedprice",
            "l_discount",
            "ps_supplycost",
            "l_quantity",
        ]
    ]

    meta = cudf.DataFrame(
        {
            "nation": cudf.Series(dtype="object"),
            "o_year": cudf.Series(dtype="int32"),
            "sum_profit": cudf.Series(dtype="float64"),
        }
    )

    partials = joined.map_partitions(
        _process_partition_agg,
        meta=meta,
    )

    final_ddf = (
        partials.groupby(["nation", "o_year"])["sum_profit"]
        .sum()
        .reset_index()
    )

    out = final_ddf.compute()
    out = out.sort_values(
        ["nation", "o_year"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return out
