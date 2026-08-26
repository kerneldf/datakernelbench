import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cupy as cp
import cudf
import dask_cudf
import torch


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _late_mask_kernel(
    receipt_ptr,
    commit_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    receipt = tl.load(receipt_ptr + offs, mask=mask, other=0)
    commit = tl.load(commit_ptr + offs, mask=mask, other=0)
    keep = mask & (receipt > commit)

    tl.store(out_ptr + offs, keep, mask=mask)
'''


_KERNEL_MODULE: Any | None = None


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for worker-local JIT."""
    tmpdir = tempfile.mkdtemp(prefix="q21_triton_")
    path = os.path.join(tmpdir, "_q21_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q21_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> Any:
    """Lazily load the on-disk Triton kernel module on each dask worker."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _empty_summary_frame() -> cudf.DataFrame:
    """Create the partition-summary schema used by dask metadata and empty partitions."""
    return cudf.DataFrame(
        {
            "kind": cudf.Series([], dtype="int8"),
            "l_orderkey": cudf.Series([], dtype="int64"),
            "l_suppkey": cudf.Series([], dtype="int64"),
            "min_suppkey": cudf.Series([], dtype="int64"),
            "max_suppkey": cudf.Series([], dtype="int64"),
            "late_count": cudf.Series([], dtype="int64"),
        }
    )


def _query_core_late_mask(
    l_receipt_sec: torch.Tensor,
    l_commit_sec: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    GPU tensor core for the lineitem late predicate.

    Runs one Triton pass over partition-local int64 datetime-second tensors and writes a
    boolean mask for l_receiptdate > l_commitdate. This replaces an eager Torch boolean
    expression and avoids extra tensor temporaries; cuDF then uses the mask for the variable
    cardinality filter/groupby that is better handled by libcudf.
    """
    n = int(l_receipt_sec.numel())
    out = torch.empty((n,), dtype=torch.bool, device=l_receipt_sec.device)
    if n == 0:
        return out

    grid = ((n + block_size - 1) // block_size,)
    _get_kernels()._late_mask_kernel[grid](
        l_receipt_sec,
        l_commit_sec,
        out,
        n,
        BLOCK_SIZE=block_size,
    )
    return out


def _process_partition_lineitem(
    df_part: cudf.DataFrame,
    triton_block_size: int = 1024,
) -> cudf.DataFrame:
    """
    Partition-local lineitem summarization.

    Runs inside dask ``map_partitions`` on an eager cuDF partition. cuDF performs the
    high-cardinality per-order and per-order/per-supplier groupbys; Triton performs the
    memory-bound late-date predicate in one fused GPU tensor kernel. Returning both summary
    roles in one dataframe lets the dask graph scan the needed lineitem columns once per
    partition instead of using two independent Torch unique/scatter stages.
    """
    if len(df_part) == 0:
        return _empty_summary_frame()

    supp_range = (
        df_part[["l_orderkey", "l_suppkey"]]
        .groupby("l_orderkey")
        .agg(["min", "max"])
        .reset_index()
    )
    supp_range.columns = ["l_orderkey", "min_suppkey", "max_suppkey"]

    receipt_sec = torch.as_tensor(
        df_part["l_receiptdate"].astype("int64").to_cupy(),
        dtype=torch.int64,
    )
    commit_sec = torch.as_tensor(
        df_part["l_commitdate"].astype("int64").to_cupy(),
        dtype=torch.int64,
    )
    late_mask = _query_core_late_mask(receipt_sec, commit_sec, triton_block_size)
    mask_arr = cp.from_dlpack(late_mask.contiguous())
    mask_series = cudf.Series(mask_arr)
    mask_series.index = df_part.index

    late_lines = df_part.loc[mask_series, ["l_orderkey", "l_suppkey"]]
    if len(late_lines) == 0:
        late_pair = cudf.DataFrame(
            {
                "l_orderkey": cudf.Series([], dtype="int64"),
                "l_suppkey": cudf.Series([], dtype="int64"),
                "late_count": cudf.Series([], dtype="int64"),
            }
        )
    else:
        late_pair = late_lines.groupby(["l_orderkey", "l_suppkey"]).size().reset_index()
        late_pair.columns = ["l_orderkey", "l_suppkey", "late_count"]

    n_supp = len(supp_range)
    supp_out = cudf.DataFrame()
    supp_out["kind"] = cudf.Series(cp.zeros(n_supp, dtype=cp.int8))
    supp_out["l_orderkey"] = supp_range["l_orderkey"].reset_index(drop=True)
    supp_out["l_suppkey"] = cudf.Series(cp.zeros(n_supp, dtype=cp.int64))
    supp_out["min_suppkey"] = supp_range["min_suppkey"].reset_index(drop=True)
    supp_out["max_suppkey"] = supp_range["max_suppkey"].reset_index(drop=True)
    supp_out["late_count"] = cudf.Series(cp.zeros(n_supp, dtype=cp.int64))

    n_late = len(late_pair)
    late_out = cudf.DataFrame()
    late_out["kind"] = cudf.Series(cp.ones(n_late, dtype=cp.int8))
    late_out["l_orderkey"] = late_pair["l_orderkey"].reset_index(drop=True)
    late_out["l_suppkey"] = late_pair["l_suppkey"].reset_index(drop=True)
    late_out["min_suppkey"] = cudf.Series(cp.zeros(n_late, dtype=cp.int64))
    late_out["max_suppkey"] = cudf.Series(cp.zeros(n_late, dtype=cp.int64))
    late_out["late_count"] = late_pair["late_count"].astype("int64").reset_index(drop=True)

    if n_late == 0:
        return supp_out
    return cudf.concat([supp_out, late_out], ignore_index=True)


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    orderstatus: str = "F",
    nation_name: str = "SAUDI ARABIA",
    limit: int = 100,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            s_name,
            count(*) AS numwait
        FROM
            supplier,
            lineitem l1,
            orders,
            nation
        WHERE
            s_suppkey = l1.l_suppkey
            AND o_orderkey = l1.l_orderkey
            AND o_orderstatus = 'F'
            AND l1.l_receiptdate > l1.l_commitdate
            AND EXISTS (
                SELECT *
                FROM lineitem l2
                WHERE
                    l2.l_orderkey = l1.l_orderkey
                    AND l2.l_suppkey <> l1.l_suppkey)
            AND NOT EXISTS (
                SELECT *
                FROM lineitem l3
                WHERE
                    l3.l_orderkey = l1.l_orderkey
                    AND l3.l_suppkey <> l1.l_suppkey
                    AND l3.l_receiptdate > l3.l_commitdate)
            AND s_nationkey = n_nationkey
            AND n_name = 'SAUDI ARABIA'
        GROUP BY
            s_name
        ORDER BY
            numwait DESC,
            s_name
        LIMIT 100;

    Description:
        TPC-H Q21 supplier-wait counting. Dask-cuDF orchestrates lazy table filters, global
        groupby reductions, joins to final orders and Saudi suppliers, and final sorting.
        Each lineitem partition is processed once: cuDF computes variable-cardinality
        groupbys, while a Triton GPU tensor kernel fuses the hot memory-bound late-date
        predicate into one coalesced pass. Compared with the reference Torch plan, this
        avoids partition-local torch.unique/scatter stages and reduces lineitem scan
        orchestration from two map_partitions stages to one shared summary stage.

    Params:
        orderstatus (str): orders.o_orderstatus literal, default 'F'.
        nation_name (str): nation.n_name literal, default 'SAUDI ARABIA'.
        limit (int): final row limit, default 100.
    """
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    meta_summary = _empty_summary_frame()

    line_summary = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]
    ].map_partitions(
        _process_partition_lineitem,
        meta=meta_summary,
    )

    supp_partials = line_summary[line_summary["kind"] == 0][
        ["l_orderkey", "min_suppkey", "max_suppkey"]
    ]

    supp_range_global = (
        supp_partials.groupby("l_orderkey")
        .agg({"min_suppkey": "min", "max_suppkey": "max"})
        .reset_index()
    )

    multi_supplier_orders = supp_range_global[
        supp_range_global["min_suppkey"] != supp_range_global["max_suppkey"]
    ][["l_orderkey"]]

    late_partials = line_summary[line_summary["kind"] == 1][
        ["l_orderkey", "l_suppkey", "late_count"]
    ]

    late_by_order_supplier = (
        late_partials.groupby(["l_orderkey", "l_suppkey"])["late_count"]
        .sum()
        .reset_index()
    )

    late_by_order_supplier = late_by_order_supplier.assign(supp_count=1)

    late_by_order = (
        late_by_order_supplier.groupby("l_orderkey")
        .agg(
            {
                "l_suppkey": "min",
                "late_count": "sum",
                "supp_count": "sum",
            }
        )
        .reset_index()
    )

    unique_late_supplier_orders = late_by_order[late_by_order["supp_count"] == 1][
        ["l_orderkey", "l_suppkey", "late_count"]
    ]

    final_orders = df_orders[df_orders["o_orderstatus"] == orderstatus][
        ["o_orderkey"]
    ].rename(columns={"o_orderkey": "l_orderkey"})

    saudi_nations = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]

    saudi_suppliers = (
        df_supplier[["s_suppkey", "s_name", "s_nationkey"]]
        .merge(
            saudi_nations,
            left_on="s_nationkey",
            right_on="n_nationkey",
        )[["s_suppkey", "s_name"]]
        .rename(columns={"s_suppkey": "l_suppkey"})
    )

    eligible = (
        unique_late_supplier_orders.merge(multi_supplier_orders, on="l_orderkey")
        .merge(final_orders, on="l_orderkey")
        .merge(saudi_suppliers, on="l_suppkey")
    )

    grouped = (
        eligible.groupby("s_name")["late_count"]
        .sum()
        .reset_index()
        .rename(columns={"late_count": "numwait"})
    )

    result = grouped.compute()

    if result.shape[0] == 0:
        return cudf.DataFrame(
            {
                "s_name": cudf.Series(dtype="object"),
                "numwait": cudf.Series(dtype="int64"),
            }
        )

    result = result.sort_values(
        ["numwait", "s_name"],
        ascending=[False, True],
    ).head(limit)

    return result.reset_index(drop=True)
