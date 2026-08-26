import os
import tempfile
import importlib.util
import linecache
import types
from typing import Optional

import torch
import cupy as cp
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _encode_pair_kernel(
    order_ptr,
    supp_ptr,
    out_ptr,
    n_elements: tl.constexpr,
    MULTIPLIER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    orderkey = tl.load(order_ptr + offs, mask=mask, other=0)
    suppkey = tl.load(supp_ptr + offs, mask=mask, other=0)
    encoded = orderkey * MULTIPLIER + suppkey

    tl.store(out_ptr + offs, encoded, mask=mask)


@triton.jit
def _decode_pair_kernel(
    code_ptr,
    order_out_ptr,
    supp_out_ptr,
    n_elements: tl.constexpr,
    MULTIPLIER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    code = tl.load(code_ptr + offs, mask=mask, other=0)
    orderkey = code // MULTIPLIER
    suppkey = code - orderkey * MULTIPLIER

    tl.store(order_out_ptr + offs, orderkey, mask=mask)
    tl.store(supp_out_ptr + offs, suppkey, mask=mask)
'''


_KERNEL_MODULE: Optional[types.ModuleType] = None
_PAIR_MULTIPLIER: int = 2_097_152


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to a real Python file and import them lazily on the worker."""
    tmpdir = tempfile.mkdtemp(prefix="q21_triton_")
    path = os.path.join(tmpdir, "_q21_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q21_triton_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_kernels() -> types.ModuleType:
    """Return the lazily loaded Triton kernel module; only compiled code is cached."""
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _launch_encode_pairs(
    l_orderkey: torch.Tensor,
    l_suppkey: torch.Tensor,
) -> torch.Tensor:
    """
    GPU tensor helper: one fused Triton pass packs (orderkey, suppkey) into an int64 key.

    This replaces Torch's 2-column stack before unique with a coalesced Triton kernel, reducing
    temporary traffic and allowing the subsequent unique to operate on a single 1D key array.
    """
    n = l_orderkey.numel()
    out = torch.empty((n,), dtype=torch.int64, device=l_orderkey.device)
    if n == 0:
        return out

    import triton

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _get_kernels()._encode_pair_kernel[grid](
        l_orderkey,
        l_suppkey,
        out,
        n,
        MULTIPLIER=_PAIR_MULTIPLIER,
        BLOCK_SIZE=1024,
    )
    return out


def _launch_decode_pairs(pair_codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor helper: one fused Triton pass decodes packed int64 pair keys.

    The kernel emits the same two tensor columns expected by the dask-cuDF partition wrapper,
    avoiding separate Torch division/modulo kernels.
    """
    n = pair_codes.numel()
    order_out = torch.empty((n,), dtype=torch.int64, device=pair_codes.device)
    supp_out = torch.empty((n,), dtype=torch.int64, device=pair_codes.device)
    if n == 0:
        return order_out, supp_out

    import triton

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _get_kernels()._decode_pair_kernel[grid](
        pair_codes,
        order_out,
        supp_out,
        n,
        MULTIPLIER=_PAIR_MULTIPLIER,
        BLOCK_SIZE=1024,
    )
    return order_out, supp_out


def _torch_to_cudf_series(tensor: torch.Tensor) -> cudf.Series:
    arr = cp.from_dlpack(tensor.contiguous())
    return cudf.Series(arr)


def _query_core_supp_range(
    l_orderkey: torch.Tensor,
    l_suppkey: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for per-partition order supplier ranges.

    On TPC-H lineitem partitions the data is normally clustered by l_orderkey.  In that common
    case this uses Torch's contiguous segment primitives instead of global unique+scatter,
    reducing work and temporary indexing.  A correctness fallback preserves reference semantics
    for non-monotonic partitions.  Dask/cuDF orchestration remains outside this tensor function.
    """
    if l_orderkey.numel() == 0:
        return (
            l_orderkey[:0],
            torch.empty((0,), dtype=torch.int64, device=l_orderkey.device),
            torch.empty((0,), dtype=torch.int64, device=l_orderkey.device),
        )

    if l_orderkey.numel() == 1:
        return l_orderkey[:1], l_suppkey[:1], l_suppkey[:1]

    is_monotonic = bool(torch.all(l_orderkey[1:] >= l_orderkey[:-1]).item())

    if is_monotonic:
        try:
            keys, counts = torch.unique_consecutive(l_orderkey, return_counts=True)
            min_supp = torch.segment_reduce(
                l_suppkey,
                reduce="min",
                lengths=counts,
                unsafe=True,
            )
            max_supp = torch.segment_reduce(
                l_suppkey,
                reduce="max",
                lengths=counts,
                unsafe=True,
            )
            return keys, min_supp, max_supp
        except Exception:
            pass

    keys, inverse = torch.unique(l_orderkey, return_inverse=True)

    min_supp = torch.full(
        (keys.shape[0],),
        torch.iinfo(torch.int64).max,
        dtype=torch.int64,
        device=l_suppkey.device,
    )
    max_supp = torch.full(
        (keys.shape[0],),
        torch.iinfo(torch.int64).min,
        dtype=torch.int64,
        device=l_suppkey.device,
    )

    min_supp.scatter_reduce_(0, inverse, l_suppkey, reduce="amin", include_self=True)
    max_supp.scatter_reduce_(0, inverse, l_suppkey, reduce="amax", include_self=True)

    return keys, min_supp, max_supp


def _process_partition_supp_range(df_part: cudf.DataFrame) -> cudf.DataFrame:
    orderkey, min_supp, max_supp = _query_core_supp_range(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _torch_to_cudf_series(orderkey),
            "min_suppkey": _torch_to_cudf_series(min_supp),
            "max_suppkey": _torch_to_cudf_series(max_supp),
        }
    )


def _query_core_late(
    l_orderkey: torch.Tensor,
    l_suppkey: torch.Tensor,
    l_receipt_day: torch.Tensor,
    l_commit_day: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for late line counts by (orderkey, suppkey).

    The partition wrapper supplies device tensors.  This keeps the reference filter semantics, then
    uses Triton fused encode/decode kernels so the variable-cardinality grouping is performed as a
    faster 1D unique over packed int64 keys rather than Torch unique over a stacked 2D tensor.
    """
    late = l_receipt_day > l_commit_day

    late_orderkey = l_orderkey[late]
    late_suppkey = l_suppkey[late]

    if late_orderkey.numel() == 0:
        return (
            late_orderkey[:0],
            late_suppkey[:0],
            torch.empty((0,), dtype=torch.int64, device=l_orderkey.device),
        )

    pair_codes = _launch_encode_pairs(late_orderkey, late_suppkey)
    unique_codes, counts = torch.unique(pair_codes, return_counts=True)
    out_orderkey, out_suppkey = _launch_decode_pairs(unique_codes)

    return out_orderkey, out_suppkey, counts


def _process_partition_late(df_part: cudf.DataFrame) -> cudf.DataFrame:
    receipt_day = (df_part["l_receiptdate"].astype("int64") // 86400).astype("int32")
    commit_day = (df_part["l_commitdate"].astype("int64") // 86400).astype("int32")

    orderkey, suppkey, late_count = _query_core_late(
        torch.as_tensor(df_part["l_orderkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(df_part["l_suppkey"].to_cupy(), dtype=torch.int64),
        torch.as_tensor(receipt_day.to_cupy(), dtype=torch.int32),
        torch.as_tensor(commit_day.to_cupy(), dtype=torch.int32),
    )

    return cudf.DataFrame(
        {
            "l_orderkey": _torch_to_cudf_series(orderkey),
            "l_suppkey": _torch_to_cudf_series(suppkey),
            "late_count": _torch_to_cudf_series(late_count),
        }
    )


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
        Implements TPC-H Q21-style supplier wait counting. The lineitem table is scanned in two
        Torch-backed partition stages:
          1. Per-order supplier min/max to identify orders with more than one distinct supplier.
          2. Per-order/per-supplier late-line counts to identify orders with exactly one late supplier.
        Dask-cuDF performs global reductions, joins with filtered orders and Saudi suppliers, and
        the final grouped count/sort/limit.

    Params:
        orderstatus (str): order status literal, default 'F'.
        nation_name (str): nation name literal, default 'SAUDI ARABIA'.
        limit (int): final row limit, default 100.
    """
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    meta_supp_range = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "min_suppkey": cudf.Series(dtype="int64"),
            "max_suppkey": cudf.Series(dtype="int64"),
        }
    )

    supp_range_partials = df_lineitem[["l_orderkey", "l_suppkey"]].map_partitions(
        _process_partition_supp_range,
        meta=meta_supp_range,
    )

    supp_range_global = (
        supp_range_partials.groupby("l_orderkey")
        .agg({"min_suppkey": "min", "max_suppkey": "max"})
        .reset_index()
    )

    multi_supplier_orders = supp_range_global[
        supp_range_global["min_suppkey"] != supp_range_global["max_suppkey"]
    ][["l_orderkey"]]

    meta_late = cudf.DataFrame(
        {
            "l_orderkey": cudf.Series(dtype="int64"),
            "l_suppkey": cudf.Series(dtype="int64"),
            "late_count": cudf.Series(dtype="int64"),
        }
    )

    late_partials = df_lineitem[
        ["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]
    ].map_partitions(
        _process_partition_late,
        meta=meta_late,
    )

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
