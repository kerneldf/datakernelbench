import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import cupy as cp
import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q3_revenue_kernel(
    price_ptr,
    discount_ptr,
    revenue_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    revenue = price * (1.0 - discount)

    tl.store(revenue_ptr + offs, revenue, mask=mask)
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real on-disk Python file and import them."""
    tmpdir = tempfile.mkdtemp(prefix="q3_triton_")
    path = os.path.join(tmpdir, "_q3_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q3_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _torch_series(t: torch.Tensor) -> cudf.Series:
    """Create a cuDF Series from a CUDA torch tensor through DLPack on GPU."""
    return cudf.Series(cp.from_dlpack(t.detach()))


def _empty_result() -> cudf.DataFrame:
    """Return an empty result with the SQL output columns and dtypes."""
    return cudf.DataFrame(
        {
            "l_orderkey": cudf.Series([], dtype="int64"),
            "revenue": cudf.Series([], dtype="float64"),
            "o_orderdate": cudf.Series([], dtype="datetime64[s]"),
            "o_shippriority": cudf.Series([], dtype="int32"),
        }
    )


def _compute_revenue_triton(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Compute line revenue on the GPU with Triton.

    The joined rows are already filtered by cuDF. This Triton kernel performs the
    memory-bound projection l_extendedprice * (1 - l_discount) in one coalesced GPU
    pass and writes a single fp64 revenue vector, avoiding PyTorch eager mask/project
    temporaries from the reference plan.
    """
    n = int(l_extendedprice.numel())
    revenue = torch.empty((n,), dtype=torch.float64, device=l_extendedprice.device)
    if n == 0:
        return revenue
    grid = (triton.cdiv(n, block_size),)
    _K._q3_revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        revenue,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return revenue


def run_query(
    tables: dict[str, cudf.DataFrame],
    mktsegment: str = "BUILDING",
    orderdate_hi: str = "1995-03-15",
    shipdate_lo: str = "1995-03-15",
    top_n: int = 10,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT l_orderkey,
               sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate,
               o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING'
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < CAST('1995-03-15' AS date)
          AND l_shipdate > CAST('1995-03-15' AS date)
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate
        LIMIT 10;

    Description:
        TPC-H Q3 - Shipping Priority. cuDF performs string filtering, date predicate
        pushdown, joins, and the final grouped sum/order operation. The bulk arithmetic
        projection for revenue runs in a Triton GPU kernel over the post-join columns.
        This is faster than the reference PyTorch hot path because it avoids building
        PyTorch boolean-mask copies, stacked composite keys, torch.unique inverse
        mappings, and scatter_add aggregation. Date predicates are pushed before joins
        to reduce joined row volume, and the Triton projection is a single coalesced
        pass over fp64 columns on the H100 memory-bound path.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables containing customer,
            orders, and lineitem.
        mktsegment (str): Customer market segment filter.
        orderdate_hi (str): Exclusive upper bound on o_orderdate.
        shipdate_lo (str): Exclusive lower bound on l_shipdate.
        top_n (int): LIMIT value.
    """
    if int(top_n) <= 0:
        return _empty_result()

    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    orderdate_hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)

    cust_f = df_customer.loc[
        df_customer["c_mktsegment"] == mktsegment,
        ["c_custkey"],
    ]

    o_orderdate_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype(
        "int32"
    )
    orders_mask = o_orderdate_days < orderdate_hi_days
    orders_f = df_orders.loc[
        orders_mask,
        ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"],
    ]

    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype(
        "int32"
    )
    lineitem_mask = l_shipdate_days > shipdate_lo_days
    lineitem_f = df_lineitem.loc[
        lineitem_mask,
        ["l_orderkey", "l_extendedprice", "l_discount"],
    ]

    co = cust_f.merge(orders_f, left_on="c_custkey", right_on="o_custkey")
    if len(co) == 0:
        return _empty_result()

    joined = co.merge(lineitem_f, left_on="o_orderkey", right_on="l_orderkey")
    if len(joined) == 0:
        return _empty_result()

    extendedprice_t = torch.as_tensor(
        joined["l_extendedprice"].astype("float64").to_cupy(),
        dtype=torch.float64,
    )
    discount_t = torch.as_tensor(
        joined["l_discount"].astype("float64").to_cupy(),
        dtype=torch.float64,
    )
    revenue_t = _compute_revenue_triton(extendedprice_t, discount_t)

    work = cudf.DataFrame(
        {
            "l_orderkey": joined["l_orderkey"],
            "o_orderdate": joined["o_orderdate"],
            "o_shippriority": joined["o_shippriority"].astype("int32"),
            "revenue": _torch_series(revenue_t),
        }
    )

    grouped = (
        work.groupby(
            ["l_orderkey", "o_orderdate", "o_shippriority"],
            sort=True,
            as_index=False,
        )
        .agg({"revenue": "sum"})
    )

    ordered = grouped.sort_values(
        ["revenue", "o_orderdate"],
        ascending=[False, True],
    ).head(int(top_n))

    return ordered[["l_orderkey", "revenue", "o_orderdate", "o_shippriority"]].reset_index(
        drop=True
    )
