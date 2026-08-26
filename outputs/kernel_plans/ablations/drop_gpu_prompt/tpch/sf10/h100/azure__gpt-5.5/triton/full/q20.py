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
def _date_mask_kernel(
    shipdate_int_ptr,
    out_mask_ptr,
    date_lo_days,
    date_hi_days,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_elements
    shipdate_i = tl.load(shipdate_int_ptr + offs, mask=in_bounds, other=0)
    shipdate_days = shipdate_i // 86400
    keep = in_bounds & (shipdate_days >= date_lo_days) & (shipdate_days < date_hi_days)
    tl.store(out_mask_ptr + offs, keep.to(tl.int8), mask=in_bounds)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to an on-disk module and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _triton_shipdate_mask(
    shipdate_int: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Build the lineitem date predicate mask on GPU with Triton.

    The kernel fuses epoch-day conversion and range comparison into one memory pass, producing a
    compact uint8 mask consumed by cuDF for the subsequent grouped join/aggregate pipeline.
    """
    n = int(shipdate_int.numel())
    out = torch.empty((n,), dtype=torch.uint8, device=shipdate_int.device)
    if n == 0:
        return out
    _K._date_mask_kernel[(triton.cdiv(n, block_size),)](
        shipdate_int,
        out,
        shipdate_lo_days,
        shipdate_hi_days,
        n,
        BLOCK_SIZE=block_size,
    )
    return out


def _empty_supplier_result(supplier_in_nation: cudf.DataFrame) -> cudf.DataFrame:
    """Return an empty cuDF result with exactly the SELECT columns and order."""
    return supplier_in_nation[["s_name", "s_address"]].head(0).reset_index(drop=True)


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_name, s_address
        FROM supplier, nation
        WHERE s_suppkey IN (
            SELECT ps_suppkey
            FROM partsupp
            WHERE ps_partkey IN (
                SELECT p_partkey
                FROM part
                WHERE p_name LIKE 'forest%')
              AND ps_availqty > (
                SELECT 0.5 * sum(l_quantity)
                FROM lineitem
                WHERE l_partkey = ps_partkey
                  AND l_suppkey = ps_suppkey
                  AND l_shipdate >= DATE '1994-01-01'
                  AND l_shipdate <  DATE '1995-01-01'))
          AND s_nationkey = n_nationkey
          AND n_name = 'CANADA'
        ORDER BY s_name;

    Description:
        TPC-H Q20. cuDF performs the string prefix filter, hash joins, groupby aggregation, and
        final ordering. Triton runs the bulk lineitem date-filter mask on GPU in a fused pass
        (epoch seconds -> epoch days -> range predicate), avoiding separate temporary predicate
        columns for that scan. The rest of the pipeline uses cuDF's optimized GPU joins/groupby
        rather than the reference eager torch.unique/scatter path, which reduces Python/Torch
        overhead and is typically faster for this variable-cardinality grouped analytic query.

    Params:
        tables: dictionary of input cuDF DataFrames.
        name_prefix: prefix for p_name, equivalent to LIKE '<prefix>%'.
        nation_name: nation filter for supplier rows.
        shipdate_lo: inclusive lower bound for l_shipdate.
        shipdate_hi: exclusive upper bound for l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    part_keys = df_part[df_part["p_name"].str.startswith(name_prefix)][["p_partkey"]]
    if len(part_keys) == 0:
        nation_filtered_empty = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
        supplier_in_nation_empty = df_supplier.merge(
            nation_filtered_empty,
            left_on="s_nationkey",
            right_on="n_nationkey",
            how="inner",
        ).reset_index(drop=True)
        return _empty_supplier_result(supplier_in_nation_empty)

    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supplier_in_nation = df_supplier.merge(
        nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)
    if len(supplier_in_nation) == 0:
        return _empty_supplier_result(supplier_in_nation)

    filtered_partsupp = df_partsupp.merge(
        part_keys,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]]
    if len(filtered_partsupp) == 0 or len(df_lineitem) == 0:
        return _empty_supplier_result(supplier_in_nation)

    shipdate_int = torch.as_tensor(
        df_lineitem["l_shipdate"].astype("int64").to_cupy(),
        dtype=torch.int64,
    )
    mask_t = _triton_shipdate_mask(shipdate_int, shipdate_lo_days, shipdate_hi_days)
    date_mask = cudf.Series(mask_t).astype("bool")
    date_mask.index = df_lineitem.index

    filtered_lineitem = df_lineitem[date_mask][["l_partkey", "l_suppkey", "l_quantity"]]
    if len(filtered_lineitem) == 0:
        return _empty_supplier_result(supplier_in_nation)

    lineitem_sum = (
        filtered_lineitem.groupby(["l_partkey", "l_suppkey"])
        .agg({"l_quantity": "sum"})
        .reset_index()
    )

    ps_with_sum = filtered_partsupp.merge(
        lineitem_sum,
        left_on=["ps_partkey", "ps_suppkey"],
        right_on=["l_partkey", "l_suppkey"],
        how="inner",
    )
    if len(ps_with_sum) == 0:
        return _empty_supplier_result(supplier_in_nation)

    qualifying_ps = ps_with_sum[
        ps_with_sum["ps_availqty"].astype("float64") > (ps_with_sum["l_quantity"] * 0.5)
    ]
    if len(qualifying_ps) == 0:
        return _empty_supplier_result(supplier_in_nation)

    qualifying_supp = qualifying_ps[["ps_suppkey"]].drop_duplicates()

    selected_supplier = supplier_in_nation.merge(
        qualifying_supp,
        left_on="s_suppkey",
        right_on="ps_suppkey",
        how="inner",
    )
    if len(selected_supplier) == 0:
        return _empty_supplier_result(supplier_in_nation)

    result = selected_supplier[["s_name", "s_address"]].sort_values("s_name").reset_index(drop=True)
    return result
