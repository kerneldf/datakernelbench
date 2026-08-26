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
def _q21_count_kernel(
    supp_id_ptr,
    distinct_supp_ptr,
    late_distinct_supp_ptr,
    counts_ptr,
    n_rows,
    num_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows

    sid = tl.load(supp_id_ptr + offs, mask=mask, other=-1)
    distinct_supp = tl.load(distinct_supp_ptr + offs, mask=mask, other=0)
    late_distinct_supp = tl.load(late_distinct_supp_ptr + offs, mask=mask, other=99)

    keep = (
        mask
        & (sid >= 0)
        & (sid < num_suppliers)
        & (distinct_supp >= 2)
        & (late_distinct_supp <= 1)
    )

    one = tl.full((BLOCK_SIZE,), 1, tl.int64)
    tl.atomic_add(counts_ptr + sid, one, sem="relaxed", mask=keep)
'''


def _load_kernels() -> Any:
    """
    Write Triton kernels to a real Python file and import them.

    Runs on CPU at module import time only. Triton JIT kernels must live in an
    on-disk module for the validator; the hot GPU path is launched from the
    imported module.
    """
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


def _empty_result_from_names(name_series: cudf.Series) -> cudf.DataFrame:
    """
    Build an empty cuDF result with the required Q21 output schema.

    Runs in cuDF. This preserves the string dtype for s_name and int64 for the
    aggregate column when predicates produce no qualifying rows.
    """
    return cudf.DataFrame(
        {
            "s_name": name_series.head(0).reset_index(drop=True),
            "numwait": cudf.Series([], dtype="int64"),
        }
    )


def _launch_count_q21(
    supp_ids: torch.Tensor,
    distinct_supp: torch.Tensor,
    late_distinct_supp: torch.Tensor,
    num_suppliers: int,
    block_size: int = 256,
) -> torch.Tensor:
    """
    Launch the fused Triton final Q21 predicate/count kernel.

    Runs on GPU. Each candidate l1 row has already been restricted by cuDF to
    status-F orders, late rows, and suppliers in the requested nation. Triton
    fuses the remaining EXISTS / NOT EXISTS predicates with the supplier count,
    avoiding PyTorch searchsorted masks, temporary selected arrays, and
    scatter_add intermediates from the reference hot path.
    """
    n_rows = int(supp_ids.numel())
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=supp_ids.device)
    if n_rows == 0 or num_suppliers == 0:
        return counts

    grid = (triton.cdiv(n_rows, block_size),)
    _K._q21_count_kernel[grid](
        supp_ids,
        distinct_supp,
        late_distinct_supp,
        counts,
        n_rows,
        num_suppliers,
        BLOCK_SIZE=block_size,
    )
    return counts


def _query_core(
    supp_ids: torch.Tensor,
    distinct_supp: torch.Tensor,
    late_distinct_supp: torch.Tensor,
    num_suppliers: int,
    block_size: int = 256,
) -> torch.Tensor:
    """
    GPU core for Q21 final aggregation.

    Runs as one Triton kernel over candidate l1 rows. The kernel checks the
    per-order distinct supplier counts corresponding to the SQL EXISTS and
    NOT EXISTS clauses and atomically accumulates numwait by sorted supplier id.
    """
    return _launch_count_q21(
        supp_ids=supp_ids,
        distinct_supp=distinct_supp,
        late_distinct_supp=late_distinct_supp,
        num_suppliers=num_suppliers,
        block_size=block_size,
    )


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
        TPC-H Q21. cuDF performs relational work that is efficient for variable
        cardinality joins and grouped distinct supplier statistics: nation to
        supplier filtering, status-F order restriction, and per-order supplier
        distinct/late-distinct aggregation. Date comparisons are evaluated as
        int32 epoch days. The final hot candidate scan runs in a fused Triton GPU
        kernel: it applies the remaining EXISTS / NOT EXISTS predicates and
        counts directly into supplier buckets in one pass. This removes the
        reference PyTorch searchsorted, boolean materialization, selected-row
        temporary, and scatter_add sequence.

    Params:
        tables (dict[str, cudf.DataFrame]): Input cuDF tables containing
            supplier, lineitem, orders, and nation.
        nation_name (str): Nation name filter; default "SAUDI ARABIA".
        orderstatus (str): Order status filter; default "F".
        block_size (int): Triton program block size for the final fused scan.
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
    )[["s_suppkey", "s_name"]]
    supp_n = supp_n.sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    if len(supp_n) == 0:
        return _empty_result_from_names(df_supplier["s_name"])

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]
    if len(orders_f) == 0:
        return _empty_result_from_names(supp_n["s_name"])

    li_joined = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]
    ].merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
    )

    if len(li_joined) == 0:
        return _empty_result_from_names(supp_n["s_name"])

    receipt_days = (
        li_joined["l_receiptdate"].astype("datetime64[s]").astype("int64") // 86400
    ).astype("int32")
    commit_days = (
        li_joined["l_commitdate"].astype("datetime64[s]").astype("int64") // 86400
    ).astype("int32")

    li_all = cudf.DataFrame(
        {
            "l_orderkey": li_joined["l_orderkey"],
            "l_suppkey": li_joined["l_suppkey"],
            "late": (receipt_days > commit_days).astype("int8"),
        }
    )

    li_supp = (
        li_all[["l_orderkey", "l_suppkey", "late"]]
        .groupby(["l_orderkey", "l_suppkey"], sort=False)
        .agg({"late": "max"})
        .reset_index()
    )

    per_order = (
        li_supp.groupby("l_orderkey", sort=False)
        .agg({"l_suppkey": "count", "late": "sum"})
        .reset_index()
    )
    per_order = per_order.rename(
        columns={
            "l_suppkey": "distinct_supp",
            "late": "late_distinct_supp",
        }
    )
    per_order["distinct_supp"] = per_order["distinct_supp"].astype("int32")
    per_order["late_distinct_supp"] = per_order["late_distinct_supp"].astype("int32")

    l1_candidates = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]]
    l1_candidates = l1_candidates.merge(
        supp_n[["s_suppkey", "supp_id"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )[["l_orderkey", "supp_id"]]

    if len(l1_candidates) == 0:
        return _empty_result_from_names(supp_n["s_name"])

    l1_stats = l1_candidates.merge(
        per_order[["l_orderkey", "distinct_supp", "late_distinct_supp"]],
        on="l_orderkey",
        how="inner",
    )[["supp_id", "distinct_supp", "late_distinct_supp"]]

    if len(l1_stats) == 0:
        return _empty_result_from_names(supp_n["s_name"])

    supp_ids_t = torch.as_tensor(l1_stats["supp_id"].to_cupy(), dtype=torch.int32)
    distinct_supp_t = torch.as_tensor(
        l1_stats["distinct_supp"].to_cupy(),
        dtype=torch.int32,
    )
    late_distinct_supp_t = torch.as_tensor(
        l1_stats["late_distinct_supp"].to_cupy(),
        dtype=torch.int32,
    )

    counts_t = _query_core(
        supp_ids=supp_ids_t,
        distinct_supp=distinct_supp_t,
        late_distinct_supp=late_distinct_supp_t,
        num_suppliers=len(supp_n),
        block_size=block_size,
    )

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
