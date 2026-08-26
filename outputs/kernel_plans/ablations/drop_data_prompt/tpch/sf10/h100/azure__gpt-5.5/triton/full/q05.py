import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q5_group_kernel(
    nation_id_ptr,
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements,
    num_groups,
    BLOCK_SIZE: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    nid = tl.load(nation_id_ptr + offs, mask=mask, other=-1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)

    one = tl.full([BLOCK_SIZE], 1.0, tl.float64)
    zero = tl.full([BLOCK_SIZE], 0.0, tl.float64)
    revenue = price * (one - discount)

    for g in tl.static_range(0, MAX_GROUPS):
        keep = mask & (nid == g)
        part = tl.sum(tl.where(keep, revenue, zero))
        tl.atomic_add(out_ptr + g, part, sem="relaxed", mask=(g < num_groups))


@triton.jit
def _q5_atomic_kernel(
    nation_id_ptr,
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements,
    num_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    nid = tl.load(nation_id_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)

    keep = mask & (nid >= 0) & (nid < num_groups)
    revenue = price * (1.0 - discount)
    tl.atomic_add(out_ptr + nid, revenue, sem="relaxed", mask=keep)
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q5_triton_")
    path = os.path.join(tmpdir, "_q5_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q5_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton Q5 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _ceil_power_of_two(x: int) -> int:
    """Return the next power of two for small Triton static group loops."""
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _aggregate_revenue_by_nation(
    nation_id: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    num_nations: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU/Triton aggregation for Q5.

    Runs a fused Triton projection plus small-group reduction:
    revenue = l_extendedprice * (1 - l_discount), reduced into one fp64 slot per
    region nation.  For normal TPC-H regions the group count is tiny, so each
    program reduces a tile for every group and emits only block-level atomics,
    avoiding PyTorch materialization of a revenue vector plus scatter_add.
    """
    out = torch.zeros(num_nations, dtype=torch.float64, device=nation_id.device)
    n = int(nation_id.numel())
    if n == 0 or num_nations == 0:
        return out

    if num_nations <= 64:
        max_groups = _ceil_power_of_two(num_nations)
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._q5_group_kernel[grid](
            nation_id,
            l_extendedprice,
            l_discount,
            out,
            n,
            num_nations,
            BLOCK_SIZE=block_size,
            MAX_GROUPS=max_groups,
        )
    else:
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._q5_atomic_kernel[grid](
            nation_id,
            l_extendedprice,
            l_discount,
            out,
            n,
            num_nations,
            BLOCK_SIZE=block_size,
        )

    return out


def _query_core(
    nation_id: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    num_nations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/Triton core for the reference aggregation.

    The hot path runs in Triton instead of eager PyTorch: projection and fp64
    group accumulation are fused into one kernel, reducing temporary HBM traffic.
    The final ordering is tiny and handled with PyTorch tensor ops.
    """
    out = _aggregate_revenue_by_nation(
        nation_id=nation_id,
        l_extendedprice=l_extendedprice,
        l_discount=l_discount,
        num_nations=num_nations,
    )
    nation_ids = torch.arange(num_nations, dtype=torch.int64, device=out.device)
    order = torch.argsort(out, descending=True)
    return nation_ids[order], out[order]


def _empty_result_like(df_nation: cudf.DataFrame) -> cudf.DataFrame:
    """Create an empty cuDF result with the required Q5 column names and dtypes."""
    return cudf.DataFrame(
        {
            "n_name": df_nation["n_name"].head(0),
            "revenue": cudf.Series([], dtype="float64"),
        }
    )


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
      GROUP BY n_name
      ORDER BY revenue DESC;

    Description:
      TPC-H Q5 — local supplier volume for a region over one year.  cuDF handles
      string filtering, date filtering, and hash joins where it is already highly
      optimized.  The bulk arithmetic aggregation runs in a fused Triton GPU
      kernel: it reads nation_id, extendedprice, and discount once, computes
      l_extendedprice * (1 - l_discount) in registers, and reduces directly to
      small fp64 per-nation accumulators.  This avoids the PyTorch intermediate
      revenue column and scatter_add hot path.

    Params:
      tables (dict[str, cudf.DataFrame]): input TPC-H tables keyed by table name.
      region_name (str): region to filter on.
      orderdate_lo (str): inclusive lower bound on order date.
      orderdate_hi (str): exclusive upper bound on order date.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    region_f = df_region[df_region["r_name"] == region_name]
    nation_f = df_nation[["n_nationkey", "n_name", "n_regionkey"]].merge(
        region_f[["r_regionkey"]],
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
    num_nations = int(len(nations_unique))
    if num_nations == 0:
        return _empty_result_like(df_nation)

    nations_unique["nation_id"] = cudf.Series(range(num_nations), dtype="int64")
    nation_map = nations_unique[["n_nationkey", "nation_id"]]

    customer_dim = df_customer[["c_custkey", "c_nationkey"]].merge(
        nation_map,
        left_on="c_nationkey",
        right_on="n_nationkey",
        how="inner",
    )
    customer_dim = customer_dim[["c_custkey", "nation_id"]].rename(
        columns={"nation_id": "c_nation_id"}
    )

    supplier_dim = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nation_map,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )
    supplier_dim = supplier_dim[["s_suppkey", "nation_id"]].rename(
        columns={"nation_id": "s_nation_id"}
    )

    orderdate_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_mask = (orderdate_days >= lo_days) & (orderdate_days < hi_days)
    orders_f = df_orders[orders_mask][["o_orderkey", "o_custkey"]]

    co = orders_f.merge(
        customer_dim,
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )
    co = co[["o_orderkey", "c_nation_id"]]

    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey",
        right_on="l_orderkey",
        how="inner",
    )

    cols = col.merge(
        supplier_dim,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )
    final_df = cols[cols["c_nation_id"] == cols["s_nation_id"]]

    nation_id_t = torch.as_tensor(final_df["c_nation_id"].to_cupy(), dtype=torch.int64)
    price_t = torch.as_tensor(final_df["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(final_df["l_discount"].to_cupy(), dtype=torch.float64)

    revenue_t = _aggregate_revenue_by_nation(
        nation_id=nation_id_t,
        l_extendedprice=price_t,
        l_discount=discount_t,
        num_nations=num_nations,
    )

    result = nations_unique[["nation_id", "n_name"]].copy()
    result["revenue"] = cudf.Series(revenue_t, dtype="float64")
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cudf.DataFrame(
        {
            "n_name": result["n_name"],
            "revenue": result["revenue"],
        }
    )
