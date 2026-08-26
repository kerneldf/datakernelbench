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
    l1_orderkey_ptr,
    supp_id_ptr,
    lo_orderkeys_ptr,
    lo_distinct_supp_ptr,
    lo_late_distinct_supp_ptr,
    counts_ptr,
    n_l1: tl.constexpr,
    n_orders: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SEARCH_ITERS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_l1

    orderkey = tl.load(l1_orderkey_ptr + offs, mask=row_mask, other=-1)
    supp_id = tl.load(supp_id_ptr + offs, mask=row_mask, other=-1)

    # Vectorized lower_bound(lo_orderkeys, orderkey).  l1 has already been filtered
    # to late rows from nation suppliers and F orders by cuDF, so every surviving
    # row is a candidate for the EXISTS / NOT EXISTS aggregate checks.
    left = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    right = left + n_orders

    for _ in tl.static_range(0, SEARCH_ITERS):
        active = row_mask & (left < right)
        mid = (left + right) // 2
        mid_key = tl.load(lo_orderkeys_ptr + mid, mask=active, other=0)
        go_right = mid_key < orderkey
        left = tl.where(active & go_right, mid + 1, left)
        right = tl.where(active & (~go_right), mid, right)

    idx = left
    in_range = row_mask & (idx < n_orders)
    found_key = tl.load(lo_orderkeys_ptr + idx, mask=in_range, other=-1)
    found = in_range & (found_key == orderkey)

    distinct_supp = tl.load(lo_distinct_supp_ptr + idx, mask=found, other=0)
    late_distinct_supp = tl.load(lo_late_distinct_supp_ptr + idx, mask=found, other=0)

    keep = found & (distinct_supp >= 2) & (late_distinct_supp <= 1) & (supp_id >= 0)
    tl.atomic_add(counts_ptr + supp_id, 1, sem="relaxed", mask=keep)
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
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


_K = _load_kernels()


def _late_flag_days(df: cudf.DataFrame) -> cudf.Series:
    """
    Compute l_receiptdate > l_commitdate in cuDF using int32 epoch-day semantics.

    This runs in cuDF before the Triton hot path.  It follows the required date
    representation for correctness while keeping date columns out of the final
    fused Triton count kernel.
    """
    receipt_days = (df["l_receiptdate"].astype("int64") // 86400).astype("int32")
    commit_days = (df["l_commitdate"].astype("int64") // 86400).astype("int32")
    return receipt_days > commit_days


def _launch_q21_count(
    l1_orderkey: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
    block_size: int = 256,
) -> torch.Tensor:
    """
    Run the fused Triton final pass on GPU.

    The kernel fuses per-l1-row aggregate lookup, EXISTS / NOT EXISTS predicates,
    and per-supplier atomic counting.  Compared with eager torch.searchsorted plus
    mask materialization plus scatter_add, this avoids several intermediate HBM
    writes and performs only one final GPU pass over candidate late l1 rows.
    """
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=l1_orderkey.device)
    n_l1 = int(l1_orderkey.numel())
    n_orders = int(lo_orderkeys.numel())
    if n_l1 == 0 or n_orders == 0 or num_suppliers == 0:
        return counts

    search_iters = max(1, int(n_orders - 1).bit_length() + 1)
    bs = int(block_size)
    grid = (triton.cdiv(n_l1, bs),)
    _K._q21_count_kernel[grid](
        l1_orderkey,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        counts,
        n_l1,
        n_orders,
        BLOCK_SIZE=bs,
        SEARCH_ITERS=search_iters,
        num_warps=4,
    )
    return counts


def _query_core(
    l1_orderkey: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
    block_size: int = 256,
) -> torch.Tensor:
    """
    GPU core for Q21 final counting.

    Inputs are already prepared by cuDF joins/groupbys.  Triton performs the hot
    final lookup/filter/count in one fused kernel, reducing temporary tensors and
    Python/Torch launch overhead relative to the reference tensor region.
    """
    return _launch_q21_count(
        l1_orderkey,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        num_suppliers,
        block_size,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
    block_size: int = 256,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT s_name, count(*) AS numwait
        FROM supplier, lineitem l1, orders, nation
        WHERE s_suppkey = l1.l_suppkey
          AND o_orderkey = l1.l_orderkey
          AND o_orderstatus = 'F'
          AND l1.l_receiptdate > l1.l_commitdate
          AND EXISTS (
              SELECT * FROM lineitem l2
              WHERE l2.l_orderkey = l1.l_orderkey
                AND l2.l_suppkey <> l1.l_suppkey)
          AND NOT EXISTS (
              SELECT * FROM lineitem l3
              WHERE l3.l_orderkey = l1.l_orderkey
                AND l3.l_suppkey <> l1.l_suppkey
                AND l3.l_receiptdate > l3.l_commitdate)
          AND s_nationkey = n_nationkey
          AND n_name = 'SAUDI ARABIA'
        GROUP BY s_name
        ORDER BY numwait DESC, s_name
        LIMIT 100;

    Description:
        cuDF handles string filters, joins, and distinct supplier aggregates where
        its hash/groupby primitives are appropriate.  The final per-lineitem hot
        path runs in a fused Triton GPU kernel: each late l1 row binary-searches
        the sorted per-order aggregate arrays, evaluates the EXISTS and NOT
        EXISTS predicates in registers, and atomically increments the supplier
        count.  This replaces eager torch.searchsorted, boolean-mask temporaries,
        selected-index materialization, and scatter_add with one GPU pass over
        the candidate rows.

    Params:
        tables: Mapping of TPC-H table name to cuDF DataFrame.
        nation_name: Nation filter for suppliers.
        orderstatus: Order status filter, normally 'F'.
        block_size: Triton block size for the fused final count kernel.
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
                "s_name": supp_n["s_name"],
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
    li_all["late"] = _late_flag_days(li_all).astype("int8")

    distinct_supp = (
        li_all.groupby("l_orderkey")["l_suppkey"]
        .nunique()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    late_distinct = (
        li_all[li_all["late"] == 1]
        .groupby("l_orderkey")["l_suppkey"]
        .nunique()
        .reset_index()
    )
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int64")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int64")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    supp_map = supp_n[["s_suppkey", "supp_id"]]
    l1 = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]
    ].merge(
        supp_map,
        left_on="l_suppkey",
        right_on="s_suppkey",
        how="inner",
    )
    l1 = l1.merge(
        orders_f,
        left_on="l_orderkey",
        right_on="o_orderkey",
        how="inner",
    )
    l1 = l1[_late_flag_days(l1)]
    l1 = l1[["l_orderkey", "supp_id"]]

    if len(l1) == 0 or len(agg) == 0:
        counts_t = torch.zeros(num_suppliers, dtype=torch.int64, device="cuda")
    else:
        l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
        supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

        lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
        lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64)
        lo_late_distinct_supp_t = torch.as_tensor(
            agg["late_distinct_supp"].to_cupy(),
            dtype=torch.int64,
        )

        counts_t = _query_core(
            l1_orderkey_t,
            supp_ids_t,
            lo_orderkeys_t,
            lo_distinct_supp_t,
            lo_late_distinct_supp_t,
            num_suppliers,
            block_size,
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
