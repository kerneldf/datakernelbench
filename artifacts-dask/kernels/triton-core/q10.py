import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import torch
import triton
import cudf
import dask_cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _revenue_kernel(
    l_extendedprice_ptr,
    l_discount_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(l_extendedprice_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=mask, other=0.0)
    revenue = price * (1.0 - discount)
    tl.store(out_ptr + offs, revenue, mask=mask)
'''


def _load_kernels() -> ModuleType:
    """Write Triton JIT source to disk and import it on each worker."""
    tmpdir = tempfile.mkdtemp(prefix="q10_triton_")
    path = os.path.join(tmpdir, "_q10_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q10_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_KERNEL_MODULE: ModuleType | None = None


def _get_kernels() -> ModuleType:
    """Lazy worker-local Triton loader; caches only kernel handles, never query data."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Runs on GPU tensors inside a cuDF partition.

    A single Triton kernel computes the float64 projection
    l_extendedprice * (1 - l_discount) in one coalesced memory pass, avoiding
    the two eager elementwise tensor kernels otherwise needed for subtraction
    and multiplication.
    """
    n = int(l_extendedprice.numel())
    out = torch.empty_like(l_extendedprice)
    if n == 0:
        return out

    grid = (triton.cdiv(n, block_size),)
    _get_kernels()._revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return out


def _query_core_orders(
    o_orderkey: torch.Tensor,
    o_custkey: torch.Tensor,
    o_order_day: torch.Tensor,
    start_day: int,
    end_day: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor orders filter matching the reference public API.

    The date predicate and key projection run on GPU tensors within each cuDF
    partition; preserving this fast PyTorch gather path avoids extra host-side
    synchronization for variable-size compaction.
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


def _query_core_revenue(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor revenue projection.

    Uses Triton for the numeric hot path, returning one float64 revenue value per
    joined fact row. Variable-cardinality aggregation remains in cuDF.
    """
    return _launch_revenue(l_extendedprice, l_discount)


def _process_partition_revenue(df_part: cudf.DataFrame) -> cudf.DataFrame:
    group_cols = [
        "c_custkey",
        "c_name",
        "c_acctbal",
        "c_phone",
        "n_name",
        "c_address",
        "c_comment",
    ]

    df_work = df_part.reset_index(drop=True)

    revenue = _query_core_revenue(
        torch.as_tensor(df_work["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_work["l_discount"].to_cupy(), dtype=torch.float64),
    )

    df_out = df_work[group_cols].copy()
    df_out["revenue"] = cudf.Series(revenue)

    return df_out.groupby(group_cols, dropna=False, as_index=False).agg({"revenue": "sum"})


def _process_partition_revenue_by_cust(df_part: cudf.DataFrame) -> cudf.DataFrame:
    """
    Partition cuDF -> GPU tensors -> Triton projection -> cuDF numeric groupby.

    The fact-side rows are reduced by customer key before any string dimension
    columns are attached. Since c_custkey uniquely determines the selected
    customer and nation attributes, this is equivalent to the final SQL GROUP BY
    but avoids grouping large string columns in the hot path.
    """
    revenue = _query_core_revenue(
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
    )

    df_out = cudf.DataFrame()
    df_out["o_custkey"] = df_part["o_custkey"].reset_index(drop=True)
    df_out["revenue"] = cudf.Series(revenue)
    return df_out.groupby(["o_custkey"], dropna=False, as_index=False).agg({"revenue": "sum"})


def _empty_result() -> cudf.DataFrame:
    """Return an empty frame with the required output schema."""
    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series(dtype="int64"),
            "c_name": cudf.Series(dtype="object"),
            "revenue": cudf.Series(dtype="float64"),
            "c_acctbal": cudf.Series(dtype="float64"),
            "n_name": cudf.Series(dtype="object"),
            "c_address": cudf.Series(dtype="object"),
            "c_phone": cudf.Series(dtype="object"),
            "c_comment": cudf.Series(dtype="object"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    start_date: str = "1993-10-01",
    end_date: str = "1994-01-01",
    returnflag: str = "R",
    result_limit: int = 20,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            c_custkey,
            c_name,
            sum(l_extendedprice * (1 - l_discount)) AS revenue,
            c_acctbal,
            n_name,
            c_address,
            c_phone,
            c_comment
        FROM
            customer,
            orders,
            lineitem,
            nation
        WHERE
            c_custkey = o_custkey
            AND l_orderkey = o_orderkey
            AND o_orderdate >= CAST('1993-10-01' AS date)
            AND o_orderdate < CAST('1994-01-01' AS date)
            AND l_returnflag = 'R'
            AND c_nationkey = n_nationkey
        GROUP BY
            c_custkey,
            c_name,
            c_acctbal,
            c_phone,
            n_name,
            c_address,
            c_comment
        ORDER BY
            revenue DESC
        LIMIT 20;

    Description:
        Dask-cuDF lazily scans, filters returned lineitems, and joins them with
        orders filtered by the reference partition GPU tensor path. Per joined
        fact partition, Triton computes l_extendedprice * (1 - l_discount) in a
        single coalesced float64 pass, then cuDF aggregates by o_custkey. The
        reduced per-customer partials are materialized and globally combined on
        GPU before sorting to the top customer keys. Only those top keys are used
        to fetch customer/nation string attributes, which avoids the reference
        hot-path join and groupby over wide string columns while preserving the
        SQL result because customer key functionally determines those columns.

    Params:
        start_date (str): inclusive lower bound for o_orderdate.
        end_date (str): exclusive upper bound for o_orderdate.
        returnflag (str): required l_returnflag value.
        result_limit (int): number of rows to return after revenue-desc ordering.
    """
    if result_limit <= 0:
        return _empty_result()

    epoch = pd.Timestamp("1970-01-01")
    start_day = int((pd.to_datetime(start_date) - epoch) // pd.Timedelta(days=1))
    end_day = int((pd.to_datetime(end_date) - epoch) // pd.Timedelta(days=1))

    output_cols = [
        "c_custkey",
        "c_name",
        "revenue",
        "c_acctbal",
        "n_name",
        "c_address",
        "c_phone",
        "c_comment",
    ]

    df_orders = tables["orders"][["o_orderkey", "o_custkey", "o_orderdate"]]

    meta_orders = cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(dtype="int64"),
            "o_custkey": cudf.Series(dtype="int64"),
        }
    )

    df_orders = df_orders.map_partitions(
        _process_partition_orders,
        start_day,
        end_day,
        meta=meta_orders,
    )

    df_lineitem = tables["lineitem"]
    df_lineitem = df_lineitem[df_lineitem["l_returnflag"] == returnflag][
        ["l_orderkey", "l_extendedprice", "l_discount"]
    ]
    df_lineitem = df_lineitem.assign(
        l_orderkey=df_lineitem["l_orderkey"].astype("int64")
    )

    df_order_lineitem = df_orders.merge(
        df_lineitem,
        left_on="o_orderkey",
        right_on="l_orderkey",
    )[
        [
            "o_custkey",
            "l_extendedprice",
            "l_discount",
        ]
    ]

    meta_cust_revenue = cudf.DataFrame(
        {
            "o_custkey": cudf.Series(dtype="int64"),
            "revenue": cudf.Series(dtype="float64"),
        }
    )

    partials = df_order_lineitem.map_partitions(
        _process_partition_revenue_by_cust,
        meta=meta_cust_revenue,
    )

    cust_revenue = partials.compute()
    if len(cust_revenue) == 0:
        return _empty_result()

    cust_revenue = (
        cust_revenue.groupby(["o_custkey"], dropna=False, as_index=False)
        .agg({"revenue": "sum"})
        .sort_values("revenue", ascending=False)
        .head(result_limit)
        .reset_index(drop=True)
    )

    top_keys = [int(x) for x in cust_revenue["o_custkey"].to_pandas().tolist()]

    df_customer = tables["customer"][
        [
            "c_custkey",
            "c_name",
            "c_acctbal",
            "c_nationkey",
            "c_address",
            "c_phone",
            "c_comment",
        ]
    ]
    df_customer = df_customer.assign(
        c_custkey=df_customer["c_custkey"].astype("int64"),
        c_nationkey=df_customer["c_nationkey"].astype("int64"),
    )
    df_customer = df_customer[df_customer["c_custkey"].isin(top_keys)]

    customer_top = df_customer.compute()

    df_nation = tables["nation"][["n_nationkey", "n_name"]]
    df_nation = df_nation.assign(
        n_nationkey=df_nation["n_nationkey"].astype("int64")
    )
    nation = df_nation.compute()

    details = customer_top.merge(
        nation,
        left_on="c_nationkey",
        right_on="n_nationkey",
    )[
        [
            "c_custkey",
            "c_name",
            "c_acctbal",
            "c_phone",
            "n_name",
            "c_address",
            "c_comment",
        ]
    ]

    result = cust_revenue.merge(
        details,
        left_on="o_custkey",
        right_on="c_custkey",
    )
    result = result.sort_values("revenue", ascending=False).head(result_limit)
    result = result[output_cols].reset_index(drop=True)

    return result
