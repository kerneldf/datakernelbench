import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q5_group_revenue_kernel(
    nation_key_ptr,
    price_ptr,
    discount_ptr,
    group_keys_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    nation_key = tl.load(nation_key_ptr + offs, mask=mask, other=-1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)

    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    zero = tl.full((BLOCK_SIZE,), 0.0, tl.float64)
    revenue = tl.where(mask, price * (one - discount), zero)

    for g in tl.static_range(0, NUM_GROUPS):
        key = tl.load(group_keys_ptr + g)
        part = tl.sum(tl.where(nation_key == key, revenue, zero))
        tl.atomic_add(out_ptr + g, part, sem="relaxed")
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q5_triton_")
    path = os.path.join(tmpdir, "_q5_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q5_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q5_group_revenue(
    nation_key: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    group_keys: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU/Triton: aggregate final joined Q5 rows by the small region nation-key set.

    This is memory-bound: each final row needs only nation key, price, and discount.
    The Triton kernel fuses projection `price * (1 - discount)` with grouped
    reduction, avoiding an intermediate revenue tensor and avoiding PyTorch
    scatter/argsort work over the joined rows.
    """
    num_groups = int(group_keys.numel())
    out = torch.zeros(num_groups, dtype=torch.float64, device=l_extendedprice.device)
    n_elements = int(l_extendedprice.numel())
    if n_elements == 0 or num_groups == 0:
        return out

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q5_group_revenue_kernel[grid](
        nation_key,
        l_extendedprice,
        l_discount,
        group_keys,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        NUM_GROUPS=num_groups,
        num_warps=4,
    )
    return out


def _query_core(
    nation_key: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    group_keys: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU/Triton core for Q5 revenue aggregation.

    Inputs are already joined/filtered by cuDF. Triton performs one fused pass
    over the remaining numeric columns and returns one float64 revenue per
    `group_keys` entry, in the same order as `group_keys`.
    """
    return _launch_q5_group_revenue(
        nation_key=nation_key,
        l_extendedprice=l_extendedprice,
        l_discount=l_discount,
        group_keys=group_keys,
        block_size=block_size,
    )


def _format_result(nations_unique: cudf.DataFrame, revenue_t: torch.Tensor) -> cudf.DataFrame:
    """
    cuDF: attach Triton-computed revenues to the filtered nation names and sort.

    This is a tiny result set, so cuDF sorting/string handling is preferable to
    custom GPU code. The revenue tensor order matches `nations_unique`, which is
    sorted by nation key before aggregation.
    """
    result = cudf.DataFrame(
        {
            "n_name": nations_unique["n_name"],
            "revenue": cudf.Series(revenue_t, dtype="float64"),
        }
    )
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)
    return cudf.DataFrame({"n_name": result["n_name"], "revenue": result["revenue"]})


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
      SELECT n_name, sum(l_extendedprice * (1 - l_discount)) AS revenue
      FROM customer, orders, lineitem, supplier, nation, region
      WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
        AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
        AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
        AND r_name = 'ASIA'
        AND o_orderdate >= DATE '1994-01-01'
        AND o_orderdate <  DATE '1995-01-01'
      GROUP BY n_name ORDER BY revenue DESC;

    Description:
      TPC-H Q5 — local supplier volume for a region over one year. cuDF handles
      string filtering and joins. The pipeline filters the small region/nation
      dimensions early, applies the order-date predicate before joins, and uses a
      composite supplier join to enforce `l_suppkey = s_suppkey` and
      `c_nationkey = s_nationkey` without a separate post-join boolean pass.
      The final numeric projection and small-group sum run in one fused Triton
      kernel, reducing temporary tensors and replacing PyTorch scatter_add.

    Params:
      tables (dict[str, cudf.DataFrame]): input TPC-H tables.
      region_name (str): region to filter on.
      orderdate_lo (str): inclusive lower order-date bound.
      orderdate_hi (str): exclusive upper order-date bound.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    region_f = df_region.loc[df_region["r_name"] == region_name, ["r_regionkey"]]
    nation_f = df_nation[["n_nationkey", "n_name", "n_regionkey"]].merge(
        region_f,
        left_on="n_regionkey",
        right_on="r_regionkey",
        how="inner",
    )

    nations_unique = (
        nation_f[["n_nationkey", "n_name"]]
        .drop_duplicates()
        .sort_values("n_nationkey")
        .reset_index(drop=True)
    )

    if len(nations_unique) == 0:
        return cudf.DataFrame(
            {
                "n_name": nations_unique["n_name"],
                "revenue": cudf.Series([], dtype="float64"),
            }
        )

    group_keys_t = torch.as_tensor(nations_unique["n_nationkey"].to_cupy(), dtype=torch.int64)
    region_nation_keys = nations_unique["n_nationkey"]

    order_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders.loc[
        (order_days >= lo_days) & (order_days < hi_days),
        ["o_orderkey", "o_custkey"],
    ]

    if len(orders_f) == 0:
        revenue_t = torch.zeros(
            int(group_keys_t.numel()),
            dtype=torch.float64,
            device=group_keys_t.device,
        )
        return _format_result(nations_unique, revenue_t)

    customer_f = df_customer.loc[
        df_customer["c_nationkey"].isin(region_nation_keys),
        ["c_custkey", "c_nationkey"],
    ]
    supplier_f = df_supplier.loc[
        df_supplier["s_nationkey"].isin(region_nation_keys),
        ["s_suppkey", "s_nationkey"],
    ]

    if len(customer_f) == 0 or len(supplier_f) == 0:
        revenue_t = torch.zeros(
            int(group_keys_t.numel()),
            dtype=torch.float64,
            device=group_keys_t.device,
        )
        return _format_result(nations_unique, revenue_t)

    co = orders_f.merge(
        customer_f,
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )[["o_orderkey", "c_nationkey"]]

    if len(co) == 0:
        revenue_t = torch.zeros(
            int(group_keys_t.numel()),
            dtype=torch.float64,
            device=group_keys_t.device,
        )
        return _format_result(nations_unique, revenue_t)

    lineitem_proj = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    col = co.merge(
        lineitem_proj,
        left_on="o_orderkey",
        right_on="l_orderkey",
        how="inner",
    )[["c_nationkey", "l_suppkey", "l_extendedprice", "l_discount"]]

    if len(col) == 0:
        revenue_t = torch.zeros(
            int(group_keys_t.numel()),
            dtype=torch.float64,
            device=group_keys_t.device,
        )
        return _format_result(nations_unique, revenue_t)

    final_df = col.merge(
        supplier_f,
        left_on=["l_suppkey", "c_nationkey"],
        right_on=["s_suppkey", "s_nationkey"],
        how="inner",
    )

    revenue_t = _query_core(
        nation_key=torch.as_tensor(final_df["c_nationkey"].to_cupy(), dtype=torch.int64),
        l_extendedprice=torch.as_tensor(final_df["l_extendedprice"].to_cupy(), dtype=torch.float64),
        l_discount=torch.as_tensor(final_df["l_discount"].to_cupy(), dtype=torch.float64),
        group_keys=group_keys_t,
        block_size=1024,
    )

    return _format_result(nations_unique, revenue_t)
