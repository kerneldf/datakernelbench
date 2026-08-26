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
def _qualify_partsupp_kernel(
    ps_availqty_ptr,
    sum_qty_ptr,
    out_mask_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    avail = tl.load(ps_availqty_ptr + offs, mask=mask, other=0).to(tl.float64)
    sum_qty = tl.load(sum_qty_ptr + offs, mask=mask, other=0.0)
    keep = mask & (sum_qty > 0.0) & (avail > (sum_qty * 0.5))

    tl.store(out_mask_ptr + offs, keep, mask=mask)
'''


def _load_kernels() -> ModuleType:
    """Write Triton JIT kernels to a real file and import them for validator-safe compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q20_triton_")
    path = os.path.join(tmpdir, "_q20_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q20_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("could not load Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result(df_supplier: cudf.DataFrame) -> cudf.DataFrame:
    """Return an empty cuDF result with the exact SELECT projection."""
    return df_supplier.head(0)[["s_name", "s_address"]].reset_index(drop=True)


def _query_core(ps_availqty: torch.Tensor, sum_qty: torch.Tensor) -> torch.Tensor:
    """
    Run the final Q20 partsupp qualification in Triton on the GPU.

    The large relational reduction is prepared with cuDF joins/groupby, while this GPU
    kernel fuses the remaining numeric predicate:
        ps_availqty > 0.5 * sum(l_quantity) AND sum(l_quantity) > 0
    into one coalesced pass without materializing intermediate arithmetic columns.
    """
    n = int(ps_availqty.numel())
    out = torch.empty((n,), dtype=torch.bool, device=ps_availqty.device)
    if n == 0:
        return out
    block_size = 256
    grid = (triton.cdiv(n, block_size),)
    _K._qualify_partsupp_kernel[grid](
        ps_availqty,
        sum_qty,
        out,
        n,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return out


def run_query(
    tables: dict[str, cudf.DataFrame],
    name_prefix: str = "forest",
    nation_name: str = "CANADA",
    shipdate_lo: str = "1994-01-01",
    shipdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_name,
            s_address
        FROM
            supplier,
            nation
        WHERE
            s_suppkey IN (
                SELECT
                    ps_suppkey
                FROM
                    partsupp
                WHERE
                    ps_partkey IN (
                        SELECT
                            p_partkey
                        FROM
                            part
                        WHERE
                            p_name LIKE '<name_prefix>%')
                    AND ps_availqty > (
                        SELECT
                            0.5 * sum(l_quantity)
                        FROM
                            lineitem
                        WHERE
                            l_partkey = ps_partkey
                            AND l_suppkey = ps_suppkey
                            AND l_shipdate >= DATE '<shipdate_lo>'
                            AND l_shipdate <  DATE '<shipdate_hi>'))
                AND s_nationkey = n_nationkey
                AND n_name = '<nation_name>'
        ORDER BY
            s_name;

    Description:
        TPC-H Q20. cuDF performs string filtering, joins, date filtering, and the grouped
        lineitem sum using optimized libcudf primitives. The remaining numeric correlated
        predicate over the joined partsupp/sum rows is executed by a fused Triton GPU
        kernel, avoiding temporary arithmetic columns for the availability comparison.
        This rewrite removes the reference plan's expensive torch.unique over concatenated
        key pairs and scatter_add inverse mapping, replacing it with GPU-native relational
        joins/groupby plus a single coalesced predicate kernel.

    Params:
        tables (dict[str, cudf.DataFrame]): input TPC-H tables keyed by table name.
        name_prefix (str): prefix filter for p_name, equivalent to LIKE '<prefix>%'.
        nation_name (str): nation filter for supplier's nation.
        shipdate_lo (str): inclusive lower bound for l_shipdate.
        shipdate_hi (str): exclusive upper bound for l_shipdate.

    Returns:
        cudf.DataFrame: columns [s_name, s_address], sorted by s_name.
    """
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_partsupp = tables["partsupp"]
    df_part = tables["part"]
    df_lineitem = tables["lineitem"]

    nation_filtered = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    if len(nation_filtered) == 0:
        return _empty_result(df_supplier)

    supplier_in_nation = df_supplier.merge(
        nation_filtered,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    ).reset_index(drop=True)
    if len(supplier_in_nation) == 0:
        return _empty_result(df_supplier)

    part_filtered = df_part[df_part["p_name"].str.startswith(name_prefix)][["p_partkey"]]
    if len(part_filtered) == 0:
        return _empty_result(df_supplier)

    filtered_partsupp = df_partsupp.merge(
        part_filtered,
        left_on="ps_partkey",
        right_on="p_partkey",
        how="inner",
    )[["ps_partkey", "ps_suppkey", "ps_availqty"]].reset_index(drop=True)
    if len(filtered_partsupp) == 0:
        return _empty_result(df_supplier)

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_shipdate_days = (df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")
    lineitem_mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)

    filtered_lineitem = df_lineitem[lineitem_mask][
        ["l_partkey", "l_suppkey", "l_quantity"]
    ].rename(
        columns={
            "l_partkey": "ps_partkey",
            "l_suppkey": "ps_suppkey",
        }
    )

    if len(filtered_lineitem) == 0:
        return _empty_result(df_supplier)

    filtered_lineitem = filtered_lineitem.reset_index(drop=True)
    filtered_lineitem["l_quantity_f64"] = filtered_lineitem["l_quantity"].astype("float64")

    ps_keys = filtered_partsupp[["ps_partkey", "ps_suppkey"]].drop_duplicates()
    relevant_lineitem = filtered_lineitem.merge(
        ps_keys,
        on=["ps_partkey", "ps_suppkey"],
        how="inner",
    )

    if len(relevant_lineitem) == 0:
        return _empty_result(df_supplier)

    qty_sums = (
        relevant_lineitem.groupby(["ps_partkey", "ps_suppkey"])["l_quantity_f64"]
        .sum()
        .reset_index()
        .rename(columns={"l_quantity_f64": "sum_qty"})
    )

    ps_with_sum = filtered_partsupp.merge(
        qty_sums,
        on=["ps_partkey", "ps_suppkey"],
        how="inner",
    ).reset_index(drop=True)

    if len(ps_with_sum) == 0:
        return _empty_result(df_supplier)

    ps_availqty_t = torch.as_tensor(ps_with_sum["ps_availqty"].to_cupy(), dtype=torch.int64)
    sum_qty_t = torch.as_tensor(ps_with_sum["sum_qty"].to_cupy(), dtype=torch.float64)

    qualify_mask_t = _query_core(ps_availqty_t, sum_qty_t)
    qualify_mask = cudf.Series(qualify_mask_t).astype("bool")

    qualifying_suppkeys = (
        ps_with_sum[qualify_mask][["ps_suppkey"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if len(qualifying_suppkeys) == 0:
        return _empty_result(df_supplier)

    result = supplier_in_nation.merge(
        qualifying_suppkeys,
        left_on="s_suppkey",
        right_on="ps_suppkey",
        how="inner",
    )[["s_name", "s_address"]]

    return result.sort_values("s_name").reset_index(drop=True)
