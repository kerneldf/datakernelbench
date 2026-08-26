import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q9_hist_kernel(
    price_ptr,
    discount_ptr,
    supplycost_ptr,
    quantity_ptr,
    nation_ptr,
    year_ptr,
    sum_ptr,
    count_ptr,
    n_elements,
    nation_min,
    year_min,
    YEAR_COUNT: tl.constexpr,
    GROUP_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    nation = tl.load(nation_ptr + offs, mask=mask, other=nation_min)
    year = tl.load(year_ptr + offs, mask=mask, other=year_min)

    price = tl.load(price_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    supplycost = tl.load(supplycost_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    quantity = tl.load(quantity_ptr + offs, mask=mask, other=0.0).to(tl.float64)

    one = tl.full([BLOCK_SIZE], 1.0, tl.float64)
    amount = tl.where(mask, price * (one - discount) - supplycost * quantity, 0.0)
    gid = (nation - nation_min) * YEAR_COUNT + (year - year_min)

    ones_i = tl.full([BLOCK_SIZE], 1, tl.int32)
    zeros_i = tl.full([BLOCK_SIZE], 0, tl.int32)

    for g in tl.static_range(0, GROUP_COUNT):
        gmask = mask & (gid == g)
        partial_sum = tl.sum(tl.where(gmask, amount, 0.0), axis=0)
        partial_count = tl.sum(tl.where(gmask, ones_i, zeros_i), axis=0)
        tl.atomic_add(sum_ptr + g, partial_sum, sem="relaxed")
        tl.atomic_add(count_ptr + g, partial_count, sem="relaxed")


@triton.jit
def _q9_row_atomic_kernel(
    price_ptr,
    discount_ptr,
    supplycost_ptr,
    quantity_ptr,
    nation_ptr,
    year_ptr,
    sum_ptr,
    count_ptr,
    n_elements,
    nation_min,
    year_min,
    YEAR_COUNT: tl.constexpr,
    GROUP_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    nation = tl.load(nation_ptr + offs, mask=mask, other=nation_min)
    year = tl.load(year_ptr + offs, mask=mask, other=year_min)
    gid = (nation - nation_min) * YEAR_COUNT + (year - year_min)
    keep = mask & (gid >= 0) & (gid < GROUP_COUNT)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0).to(tl.float64)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0).to(tl.float64)
    supplycost = tl.load(supplycost_ptr + offs, mask=keep, other=0.0).to(tl.float64)
    quantity = tl.load(quantity_ptr + offs, mask=keep, other=0.0).to(tl.float64)

    one = tl.full([BLOCK_SIZE], 1.0, tl.float64)
    amount = price * (one - discount) - supplycost * quantity

    tl.atomic_add(sum_ptr + gid, amount, sem="relaxed", mask=keep)
    tl.atomic_add(
        count_ptr + gid,
        tl.full([BLOCK_SIZE], 1, tl.int32),
        sem="relaxed",
        mask=keep,
    )
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q9_triton_")
    path = os.path.join(tmpdir, "_q9_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q9_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import specification for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K: ModuleType = _load_kernels()


def _empty_result(df_nation: cudf.DataFrame) -> cudf.DataFrame:
    """Create an empty cuDF result with the exact output columns and expected dtypes."""
    nation = df_nation["n_name"].head(0).reset_index(drop=True)
    nation.name = "nation"
    return cudf.DataFrame(
        {
            "nation": nation,
            "o_year": cudf.Series([], dtype="int32"),
            "sum_profit": cudf.Series([], dtype="float64"),
        }
    )


def _launch_q9_aggregate(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
    s_nationkey: torch.Tensor,
    o_year: torch.Tensor,
    nation_min: int,
    nation_count: int,
    year_min: int,
    year_count: int,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the GPU hot path in Triton.

    This fuses projection and grouped aggregation for Q9: each joined row computes
    amount = extendedprice * (1 - discount) - supplycost * quantity in registers and
    accumulates into dense (nation, year) bins. For the normal TPC-H shape the
    block-histogram kernel reads each numeric column once and performs one atomic
    update per block per group, avoiding a materialized amount column and cuDF's
    general-purpose groupby over the large joined table.
    """
    n_elements = int(l_extendedprice.numel())
    group_count = int(nation_count * year_count)

    sum_out = torch.zeros(group_count, dtype=torch.float64, device=l_extendedprice.device)
    count_out = torch.zeros(group_count, dtype=torch.int32, device=l_extendedprice.device)

    if n_elements == 0 or group_count == 0:
        return sum_out, count_out

    if group_count <= 512:
        grid = (triton.cdiv(n_elements, block_size),)
        _K._q9_hist_kernel[grid](
            l_extendedprice,
            l_discount,
            ps_supplycost,
            l_quantity,
            s_nationkey,
            o_year,
            sum_out,
            count_out,
            n_elements,
            nation_min,
            year_min,
            YEAR_COUNT=year_count,
            GROUP_COUNT=group_count,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
    else:
        grid = (triton.cdiv(n_elements, block_size),)
        _K._q9_row_atomic_kernel[grid](
            l_extendedprice,
            l_discount,
            ps_supplycost,
            l_quantity,
            s_nationkey,
            o_year,
            sum_out,
            count_out,
            n_elements,
            nation_min,
            year_min,
            YEAR_COUNT=year_count,
            GROUP_COUNT=group_count,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )

    return sum_out, count_out


def _query_core(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    ps_supplycost: torch.Tensor,
    l_quantity: torch.Tensor,
    s_nationkey: torch.Tensor,
    o_year: torch.Tensor,
    nation_min: int,
    nation_count: int,
    year_min: int,
    year_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Triton implementation of the numeric Q9 core.

    Inputs are already joined by cuDF. Triton performs the memory-bound scan,
    computes profit in registers, and aggregates into dense nation/year bins in a
    single GPU kernel launch to reduce HBM traffic and temporary columns.
    """
    return _launch_q9_aggregate(
        l_extendedprice,
        l_discount,
        ps_supplycost,
        l_quantity,
        s_nationkey,
        o_year,
        nation_min,
        nation_count,
        year_min,
        year_count,
    )


def run_query(tables: dict[str, cudf.DataFrame], name_pattern: str = "green") -> cudf.DataFrame:
    """
    SQL:
        SELECT nation, o_year, sum(amount) AS sum_profit
        FROM (
            SELECT n_name AS nation,
                   extract(year FROM o_orderdate) AS o_year,
                   l_extendedprice * (1 - l_discount)
                     - ps_supplycost * l_quantity AS amount
            FROM part, supplier, lineitem, partsupp, orders, nation
            WHERE s_suppkey = l_suppkey
              AND ps_suppkey = l_suppkey
              AND ps_partkey = l_partkey
              AND p_partkey = l_partkey
              AND o_orderkey = l_orderkey
              AND s_nationkey = n_nationkey
              AND p_name LIKE '%green%'
        ) AS profit
        GROUP BY nation, o_year
        ORDER BY nation, o_year DESC;

    Description:
        TPC-H Q9 product type profit measure. cuDF handles string filtering,
        relational joins, date year extraction, and final small result formatting.
        The large numeric hot path runs in Triton: profit projection and
        (nation, year) summation are fused into one GPU pass over the joined rows,
        avoiding materializing the per-row amount column and avoiding a large
        general-purpose cuDF groupby for the aggregate.

    Params:
        tables: Mapping of table name to cuDF DataFrame.
        name_pattern: Substring/regex pattern with optional '%' wildcards removed,
            matching the reference p_name.str.contains behavior.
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

    li_cols = [
        "l_partkey",
        "l_suppkey",
        "l_orderkey",
        "l_extendedprice",
        "l_discount",
        "l_quantity",
    ]
    li_parts = df_lineitem[li_cols].merge(
        parts_filtered,
        left_on="l_partkey",
        right_on="p_partkey",
        how="inner",
    )
    if len(li_parts) == 0:
        return _empty_result(df_nation)

    li_ps = li_parts.merge(
        df_partsupp[["ps_partkey", "ps_suppkey", "ps_supplycost"]],
        left_on=["l_partkey", "l_suppkey"],
        right_on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )
    if len(li_ps) == 0:
        return _empty_result(df_nation)

    li_ps_s = li_ps.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )
    if len(li_ps_s) == 0:
        return _empty_result(df_nation)

    joined = li_ps_s.merge(
        df_orders[["o_orderkey", "o_orderdate"]],
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )
    n_rows = len(joined)
    if n_rows == 0:
        return _empty_result(df_nation)

    o_year_s = joined["o_orderdate"].dt.year.astype("int32")
    s_nation_s = joined["s_nationkey"].astype("int32")

    nation_min = int(s_nation_s.min())
    nation_max = int(s_nation_s.max())
    year_min = int(o_year_s.min())
    year_max = int(o_year_s.max())
    nation_count = nation_max - nation_min + 1
    year_count = year_max - year_min + 1

    l_extendedprice_t = torch.as_tensor(
        joined["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    l_discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    ps_supplycost_t = torch.as_tensor(
        joined["ps_supplycost"].to_cupy(), dtype=torch.float64
    )
    l_quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    s_nationkey_t = torch.as_tensor(s_nation_s.to_cupy(), dtype=torch.int32)
    o_year_t = torch.as_tensor(o_year_s.to_cupy(), dtype=torch.int32)

    sum_out, count_out = _query_core(
        l_extendedprice_t,
        l_discount_t,
        ps_supplycost_t,
        l_quantity_t,
        s_nationkey_t,
        o_year_t,
        nation_min,
        nation_count,
        year_min,
        year_count,
    )

    group_count = nation_count * year_count
    grouped = cudf.DataFrame(
        {
            "gid": cudf.Series(range(group_count), dtype="int32"),
            "sum_profit": cudf.Series(sum_out),
            "cnt": cudf.Series(count_out),
        }
    )
    grouped = grouped[grouped["cnt"] > 0]
    if len(grouped) == 0:
        return _empty_result(df_nation)

    grouped["n_nationkey"] = (
        (grouped["gid"] // year_count) + nation_min
    ).astype(df_nation["n_nationkey"].dtype)
    grouped["o_year"] = ((grouped["gid"] % year_count) + year_min).astype("int32")

    result = grouped[["n_nationkey", "o_year", "sum_profit"]].merge(
        df_nation[["n_nationkey", "n_name"]],
        on="n_nationkey",
        how="inner",
    )

    if len(result) == 0:
        return _empty_result(df_nation)

    result = result.rename(columns={"n_name": "nation"})
    result = result[["nation", "o_year", "sum_profit"]]
    result = result.sort_values(
        ["nation", "o_year"], ascending=[True, False]
    ).reset_index(drop=True)

    return cudf.DataFrame(
        {
            "nation": result["nation"],
            "o_year": result["o_year"],
            "sum_profit": result["sum_profit"],
        }
    )
