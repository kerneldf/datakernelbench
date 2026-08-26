import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q9_profit_agg_kernel(
    price_ptr,
    discount_ptr,
    supplycost_ptr,
    quantity_ptr,
    nationkey_ptr,
    year_ptr,
    sum_ptr,
    count_ptr,
    n_elements: tl.constexpr,
    YEAR_BASE: tl.constexpr,
    YEAR_SPAN: tl.constexpr,
    N_NATIONS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    nation = tl.load(nationkey_ptr + offs, mask=mask, other=-1)
    year = tl.load(year_ptr + offs, mask=mask, other=YEAR_BASE - 1)
    yoff = year - YEAR_BASE

    valid = mask & (nation >= 0) & (nation < N_NATIONS) & (yoff >= 0) & (yoff < YEAR_SPAN)
    group_idx = nation * YEAR_SPAN + yoff

    price = tl.load(price_ptr + offs, mask=valid, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=valid, other=0.0)
    supplycost = tl.load(supplycost_ptr + offs, mask=valid, other=0.0)
    quantity = tl.load(quantity_ptr + offs, mask=valid, other=0.0)

    one_f64 = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    amount = price * (one_f64 - discount) - supplycost * quantity

    tl.atomic_add(sum_ptr + group_idx, amount, sem="relaxed", mask=valid)
    tl.atomic_add(count_ptr + group_idx, tl.full((BLOCK_SIZE,), 1, tl.int32), sem="relaxed", mask=valid)
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation on GPU."""
    tmpdir = tempfile.mkdtemp(prefix="q9_triton_")
    path = os.path.join(tmpdir, "_q9_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q9_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create import spec for Triton Q9 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _as_torch_f64(col: Any) -> torch.Tensor:
    """Convert a cuDF numeric column to a CUDA torch.float64 tensor; data stays on GPU."""
    return torch.as_tensor(col.to_cupy(), dtype=torch.float64)


def _as_torch_i64(col: Any) -> torch.Tensor:
    """Convert a cuDF integer column to a CUDA torch.int64 tensor; data stays on GPU."""
    return torch.as_tensor(col.to_cupy(), dtype=torch.int64)


def _as_torch_i32(col: Any) -> torch.Tensor:
    """Convert a cuDF integer column to a CUDA torch.int32 tensor; data stays on GPU."""
    return torch.as_tensor(col.to_cupy(), dtype=torch.int32)


def _launch_profit_agg(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
    s_nationkey: torch.Tensor,
    o_year: torch.Tensor,
    year_base: int,
    year_span: int,
    n_nations: int,
    block_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the fused Triton GPU hot path for Q9.

    The kernel performs the projection
    l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity
    and directly atomically aggregates into fixed nation/year bins, avoiding a large
    intermediate amount column and avoiding a cuDF groupby over the joined fact rows.
    """
    n = int(l_extendedprice.numel())
    device = l_extendedprice.device
    total_groups = int(n_nations * year_span)
    sum_out = torch.zeros(total_groups, dtype=torch.float64, device=device)
    count_out = torch.zeros(total_groups, dtype=torch.int32, device=device)

    if n == 0 or total_groups == 0:
        return sum_out, count_out

    grid = (triton.cdiv(n, block_size),)
    _K._q9_profit_agg_kernel[grid](
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        s_nationkey,
        o_year,
        sum_out,
        count_out,
        n,
        YEAR_BASE=int(year_base),
        YEAR_SPAN=int(year_span),
        N_NATIONS=int(n_nations),
        BLOCK_SIZE=int(block_size),
        num_warps=4,
    )
    return sum_out, count_out


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
    s_nationkey: torch.Tensor,
    o_year: torch.Tensor,
    year_base: int,
    year_span: int,
    n_nations: int,
    block_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU core for Q9.

    Runs in Triton on CUDA: fuses amount computation and small-cardinality
    nation/year aggregation in one pass over the joined rows. This is faster than
    materializing an amount vector and then invoking a large cuDF groupby because it
    reduces HBM traffic and temporary allocations on the memory-bound hot path.
    """
    return _launch_profit_agg(
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        s_nationkey,
        o_year,
        year_base,
        year_span,
        n_nations,
        block_size,
    )


def _empty_result(df_nation: cudf.DataFrame) -> cudf.DataFrame:
    """Build an empty cuDF result with the exact Q9 output column names and dtypes."""
    return cudf.DataFrame(
        {
            "nation": df_nation["n_name"].head(0).reset_index(drop=True),
            "o_year": cudf.Series([], dtype="int32"),
            "sum_profit": cudf.Series([], dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_pattern: str = "green",
    block_size: int = 256,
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
                part, supplier, lineitem, partsupp, orders, nation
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
        TPC-H Q9 - Product Type Profit Measure. cuDF performs string filtering and
        relational joins, including an optimized join order that filters partsupp by
        matching parts before joining lineitem. The hot projection plus GROUP BY
        aggregation runs in one fused Triton GPU kernel over the joined rows:
        it computes profit in registers and atomically accumulates into small
        nation/year bins. This avoids materializing the large amount column and avoids
        a full cuDF groupby on the joined fact table, reducing temporary memory and
        HBM traffic.

    Params:
        tables: Mapping from TPC-H table name to cuDF DataFrame.
        name_pattern: Substring/pattern used as in p_name LIKE '%...%'; percent signs
            are stripped to match the reference behavior.
        block_size: Triton program block size for the fused aggregation kernel.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_partsupp = tables["partsupp"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    pat = name_pattern.replace("%", "")

    parts_filtered = df_part[df_part["p_name"].str.contains(pat)][["p_partkey"]]
    if len(parts_filtered) == 0:
        return _empty_result(df_nation)

    ps_filtered = df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]].merge(
        parts_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
    )[["ps_partkey", "ps_suppkey", "ps_supplycost"]]

    if len(ps_filtered) == 0:
        return _empty_result(df_nation)

    li_ps = df_lineitem[
        [
            "l_partkey",
            "l_suppkey",
            "l_orderkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
        ]
    ].merge(
        ps_filtered,
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
    )[
        [
            "l_suppkey",
            "l_orderkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
            "ps_supplycost",
        ]
    ]

    if len(li_ps) == 0:
        return _empty_result(df_nation)

    li_ps_s = li_ps.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )[
        [
            "l_orderkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
            "ps_supplycost",
            "s_nationkey",
        ]
    ]

    if len(li_ps_s) == 0:
        return _empty_result(df_nation)

    joined = li_ps_s.merge(
        df_orders[["o_orderkey", "o_orderdate"]],
        left_on="l_orderkey",
        right_on="o_orderkey",
    )[
        [
            "l_extendedprice",
            "l_discount",
            "l_quantity",
            "ps_supplycost",
            "s_nationkey",
            "o_orderdate",
        ]
    ]

    n_joined = len(joined)
    if n_joined == 0:
        return _empty_result(df_nation)

    o_year_col = joined["o_orderdate"].dt.year.astype("int32")
    year_base = int(o_year_col.min())
    year_max = int(o_year_col.max())
    year_span = int(year_max - year_base + 1)
    n_nations = int(df_nation["n_nationkey"].max()) + 1

    sum_out, count_out = _query_core(
        _as_torch_f64(joined["l_extendedprice"]),
        _as_torch_f64(joined["l_discount"]),
        _as_torch_f64(joined["ps_supplycost"]),
        _as_torch_f64(joined["l_quantity"]),
        _as_torch_i64(joined["s_nationkey"]),
        _as_torch_i32(o_year_col),
        year_base,
        year_span,
        n_nations,
        block_size,
    )

    total_groups = int(n_nations * year_span)
    idx = torch.arange(total_groups, dtype=torch.int64, device=sum_out.device)
    nation_keys = torch.div(idx, int(year_span), rounding_mode="floor").to(torch.int64)
    years = (idx - nation_keys * int(year_span) + int(year_base)).to(torch.int32)

    grouped = cudf.DataFrame(
        {
            "n_nationkey": cudf.Series(nation_keys),
            "o_year": cudf.Series(years),
            "sum_profit": cudf.Series(sum_out),
            "_cnt": cudf.Series(count_out),
        }
    )
    grouped = grouped[grouped["_cnt"] > 0].drop(columns=["_cnt"])

    if len(grouped) == 0:
        return _empty_result(df_nation)

    result = grouped.merge(
        df_nation[["n_nationkey", "n_name"]],
        on="n_nationkey",
        how="inner",
    )
    result = result.rename(columns={"n_name": "nation"})
    result = result[["nation", "o_year", "sum_profit"]]
    result = result.sort_values(["nation", "o_year"], ascending=[True, False]).reset_index(drop=True)

    return cudf.DataFrame(
        {
            "nation": result["nation"],
            "o_year": result["o_year"].astype("int32"),
            "sum_profit": result["sum_profit"],
        }
    )
