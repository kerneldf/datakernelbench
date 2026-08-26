import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q5_grouped_revenue_kernel(
    nation_key_ptr,
    price_ptr,
    discount_ptr,
    out_ptr,
    n_elements: tl.constexpr,
    OUT_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    nation_key = tl.load(nation_key_ptr + offs, mask=mask, other=-1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    revenue = price * (1.0 - discount)

    for g in tl.static_range(0, OUT_SIZE):
        part = tl.sum(tl.where(mask & (nation_key == g), revenue, 0.0))
        tl.atomic_add(out_ptr + g, part, sem="relaxed")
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
        raise ImportError("Could not create import spec for Triton Q5 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    nation_key: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    out_size: int,
    block_size: int = 2048,
) -> torch.Tensor:
    """
    Runs on GPU with one Triton kernel.

    The input rows have already been joined/filtered by cuDF.  This fused Triton pass
    computes l_extendedprice * (1 - l_discount) and accumulates directly into a small
    dense nation-key revenue vector, avoiding PyTorch eager temporaries and scatter_add.
    """
    out = torch.zeros(out_size, dtype=torch.float64, device=l_extendedprice.device)
    n_elements = int(l_extendedprice.numel())
    if n_elements == 0 or out_size == 0:
        return out

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q5_grouped_revenue_kernel[grid](
        nation_key,
        l_extendedprice,
        l_discount,
        out,
        n_elements,
        out_size,
        BLOCK_SIZE=block_size,
    )
    return out


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
    block_size: int = 2048,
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
        TPC-H Q5 — local supplier volume for a region over one year.  cuDF performs
        string handling, date filtering, and hash joins, but the plan pushes the small
        region/nation predicates into customer and supplier before the large joins.
        The final projection and grouped revenue aggregation run in one fused Triton
        GPU kernel, which is faster for this memory-bound scan because it avoids
        materializing a revenue column and avoids PyTorch scatter_add temporaries.

    Params:
        tables (dict[str, cudf.DataFrame]): input cuDF tables keyed by table name.
        region_name (str): region to filter on.
        orderdate_lo (str): inclusive lower bound on order date.
        orderdate_hi (str): exclusive upper bound on order date.
        block_size (int): Triton tile size for the final fused aggregation kernel.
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
    nation_f = df_nation.merge(
        region_f[["r_regionkey"]],
        left_on="n_regionkey",
        right_on="r_regionkey",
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

    nation_keys = nations_unique["n_nationkey"]

    customer_f = df_customer[df_customer["c_nationkey"].isin(nation_keys)][
        ["c_custkey", "c_nationkey"]
    ]

    supplier_f = df_supplier[df_supplier["s_nationkey"].isin(nation_keys)][
        ["s_suppkey", "s_nationkey"]
    ]

    orderdate_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(orderdate_days >= lo_days) & (orderdate_days < hi_days)][
        ["o_orderkey", "o_custkey"]
    ]

    co = customer_f.merge(
        orders_f,
        left_on="c_custkey",
        right_on="o_custkey",
    )[["o_orderkey", "c_nationkey"]]

    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey",
        right_on="l_orderkey",
    )[["c_nationkey", "l_suppkey", "l_extendedprice", "l_discount"]]

    final_rows = col.merge(
        supplier_f,
        left_on=["l_suppkey", "c_nationkey"],
        right_on=["s_suppkey", "s_nationkey"],
    )[["c_nationkey", "l_extendedprice", "l_discount"]]

    out_size = int(df_nation["n_nationkey"].max()) + 1

    revenue_all_t = _query_core(
        torch.as_tensor(final_rows["c_nationkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(final_rows["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(final_rows["l_discount"].to_cupy(), dtype=torch.float64),
        out_size,
        block_size=block_size,
    )

    all_revenue = cudf.DataFrame(
        {
            "n_nationkey": cudf.Series(
                torch.arange(out_size, dtype=torch.int64, device=revenue_all_t.device),
                dtype="int64",
            ),
            "revenue": cudf.Series(revenue_all_t, dtype="float64"),
        }
    )

    result = nations_unique.merge(all_revenue, on="n_nationkey", how="left")
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cudf.DataFrame(
        {
            "n_name": result["n_name"],
            "revenue": result["revenue"],
        }
    )
