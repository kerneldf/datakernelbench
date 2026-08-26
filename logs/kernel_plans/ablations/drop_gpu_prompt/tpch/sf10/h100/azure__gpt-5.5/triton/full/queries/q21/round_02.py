import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cudf
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q21_count_supp_kernel(
    supp_id_ptr,
    counts_ptr,
    n_rows,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows
    supp_id = tl.load(supp_id_ptr + offs, mask=mask, other=-1)
    keep = mask & (supp_id >= 0)
    tl.atomic_add(counts_ptr + supp_id, 1, sem="relaxed", mask=keep)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to disk and import them so Triton JIT sees real source files."""
    tmpdir = tempfile.mkdtemp(prefix="q21_triton_")
    path = os.path.join(tmpdir, "_q21_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q21_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_count_supp(
    supp_ids: torch.Tensor,
    num_suppliers: int,
    block_size: int = 256,
) -> torch.Tensor:
    """
    Count selected supplier ids in one Triton GPU pass.

    cuDF performs the high-cardinality joins/groupbys.  After those relational
    predicates have reduced Q21 to qualifying l1 rows, this fused Triton kernel
    does only the hot final projection and aggregation, avoiding torch mask,
    arange, selected-index, ones, and scatter_add temporaries.
    """
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=supp_ids.device)
    n_rows = int(supp_ids.numel())
    if n_rows == 0 or num_suppliers == 0:
        return counts
    bs = int(block_size)
    grid = (triton.cdiv(n_rows, bs),)
    _K._q21_count_supp_kernel[grid](
        supp_ids,
        counts,
        n_rows,
        BLOCK_SIZE=bs,
        num_warps=4,
    )
    return counts


def _query_core(
    supp_ids: torch.Tensor,
    num_suppliers: int,
    block_size: int = 256,
) -> torch.Tensor:
    """
    Triton GPU core for Q21 final GROUP BY count.

    The input tensor contains one supplier id for each row that already satisfies
    all SQL predicates.  Triton performs a single memory-bound atomic count pass,
    which is cheaper than the reference eager PyTorch searchsorted/mask/scatter
    region and produces one int64 count per supplier-name slot.
    """
    return _launch_count_supp(supp_ids, num_suppliers, block_size)


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
    block_size: int = 256,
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
                WHERE l2.l_orderkey = l1.l_orderkey
                  AND l2.l_suppkey <> l1.l_suppkey)
            AND NOT EXISTS (
                SELECT *
                FROM lineitem l3
                WHERE l3.l_orderkey = l1.l_orderkey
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
        cuDF handles string filters, joins, and distinct per-order supplier
        aggregates using its optimized relational primitives.  Instead of doing
        the reference final PyTorch binary searches over every l1 candidate,
        this plan materializes the qualifying orderkeys in cuDF, joins them to
        late lineitems from the requested nation, and runs a small fused Triton
        GPU kernel for the final supplier count.  The Triton hot path is a
        single coalesced scan plus int64 atomic aggregation, reducing temporary
        tensor traffic and launch overhead in the final GROUP BY count.

    Params:
        tables: Mapping from table name to cuDF DataFrame.
        nation_name: Nation name filter; defaults to 'SAUDI ARABIA'.
        orderstatus: Order status filter; defaults to 'F'.
        block_size: Triton block size for the fused count kernel.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(
        nation_f,
        left_on="s_nationkey",
        right_on="n_nationkey",
        how="inner",
    )
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    num_suppliers = len(supp_n)
    if num_suppliers == 0:
        return cudf.DataFrame(
            {
                "s_name": supp_n["s_name"].head(0),
                "numwait": cudf.Series([], dtype="int64"),
            }
        )

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    li_all = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]
    ].merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )
    li_all = li_all[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    late_distinct = (
        li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")

    eligible_orders = agg[
        (agg["distinct_supp"] >= 2) & (agg["late_distinct_supp"] <= 1)
    ][["l_orderkey"]]

    if len(eligible_orders) == 0:
        counts_t = torch.zeros(num_suppliers, dtype=torch.int64, device="cuda")
    else:
        supp_map = supp_n[["s_suppkey", "supp_id"]]
        l1 = df_lineitem[
            ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]
        ].merge(
            supp_map,
            left_on="l_suppkey",
            right_on="s_suppkey",
            how="inner",
        )
        l1 = l1[l1["l_receiptdate"] > l1["l_commitdate"]]
        l1 = l1[["l_orderkey", "supp_id"]].merge(
            eligible_orders,
            on="l_orderkey",
            how="inner",
        )

        if len(l1) == 0:
            counts_t = torch.zeros(num_suppliers, dtype=torch.int64, device="cuda")
        else:
            supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)
            counts_t = _query_core(supp_ids_t, num_suppliers, block_size)

    result = cudf.DataFrame(
        {
            "s_name": supp_n["s_name"].reset_index(drop=True),
            "numwait": cudf.Series(counts_t),
        }
    )
    result = result[result["numwait"] > 0]
    result = (
        result.sort_values(["numwait", "s_name"], ascending=[False, True])
        .head(100)
        .reset_index(drop=True)
    )
    return result
