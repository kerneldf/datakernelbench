import os
import tempfile
import importlib.util
import linecache
import types

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _mark_late_orders_kernel(
    l_orderkey_ptr,
    l_commitdate_days_ptr,
    l_receiptdate_days_ptr,
    late_flag_ptr,
    n_lineitem,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_lineitem

    commit_days = tl.load(l_commitdate_days_ptr + offs, mask=mask, other=0)
    receipt_days = tl.load(l_receiptdate_days_ptr + offs, mask=mask, other=0)
    late = mask & (commit_days < receipt_days)

    orderkey = tl.load(l_orderkey_ptr + offs, mask=late, other=0)
    one = tl.full((BLOCK_SIZE,), 1, tl.uint8)
    tl.store(late_flag_ptr + orderkey, one, mask=late)


@triton.jit
def _count_q4_orders_kernel(
    o_orderkey_ptr,
    o_orderdate_days_ptr,
    o_priority_codes_ptr,
    late_flag_ptr,
    counts_ptr,
    date_lo_days,
    date_hi_days,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
    NUM_PRIORITIES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    orderdate_days = tl.load(o_orderdate_days_ptr + offs, mask=mask, other=date_hi_days)
    in_date = mask & (orderdate_days >= date_lo_days) & (orderdate_days < date_hi_days)

    orderkey = tl.load(o_orderkey_ptr + offs, mask=in_date, other=0)
    has_late_line = tl.load(late_flag_ptr + orderkey, mask=in_date, other=0) != 0
    keep = in_date & has_late_line

    priority_code = tl.load(o_priority_codes_ptr + offs, mask=keep, other=-1)

    one_i64 = tl.full((BLOCK_SIZE,), 1, tl.int64)
    zero_i64 = tl.full((BLOCK_SIZE,), 0, tl.int64)

    for g in tl.static_range(0, NUM_PRIORITIES):
        vals = tl.where(keep & (priority_code == g), one_i64, zero_i64)
        block_count = tl.sum(vals, axis=0)
        tl.atomic_add(counts_ptr + g, block_count, sem="relaxed")
'''


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q4_triton_")
    path = os.path.join(tmpdir, "_q4_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q4_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Could not create import spec for Triton Q4 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _datetime_days_tensor(series: cudf.Series) -> torch.Tensor:
    """
    Convert a cuDF datetime64[s] column to a GPU torch int32 epoch-day tensor.

    cuDF performs the datetime cast/divide; the returned tensor is consumed by
    Triton kernels. This follows the reference date encoding exactly.
    """
    return torch.as_tensor(((series.astype("int64") // 86400).astype("int32")).to_cupy(), dtype=torch.int32)


def _int64_tensor(series: cudf.Series) -> torch.Tensor:
    """Expose an int64 cuDF column as a CUDA torch tensor without a host copy."""
    return torch.as_tensor(series.to_cupy(), dtype=torch.int64)


def _priority_codes_and_categories(df_orders: cudf.DataFrame) -> tuple[torch.Tensor, list[object]]:
    """
    Encode order priorities with cuDF categories, returning GPU codes plus host labels.

    cuDF handles string/category processing; Triton only scans compact integer codes,
    which avoids string work in the hot path.
    """
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = torch.as_tensor(priority_cat.cat.codes.to_cupy(), dtype=torch.int32)
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    return priority_codes, priority_categories


def _launch_mark_late_orders(
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    max_orderkey: int,
    block_size: int,
) -> torch.Tensor:
    """
    GPU/Triton stage 1: scan lineitem once and build a byte flag table by orderkey.

    This replaces torch.unique/torch.isin with a direct existence bitmap. The scan is
    memory-bound and fused into one Triton pass over l_orderkey, l_commitdate, and
    l_receiptdate, storing one byte for orders with at least one late lineitem.
    """
    device = l_orderkey.device
    flags = torch.zeros(max_orderkey + 1, dtype=torch.uint8, device=device)
    n_lineitem = int(l_orderkey.numel())
    if n_lineitem == 0:
        return flags

    grid = (triton.cdiv(n_lineitem, block_size),)
    _K._mark_late_orders_kernel[grid](
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        flags,
        n_lineitem,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return flags


def _launch_count_orders(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_priority_codes: torch.Tensor,
    late_flags: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
    block_size: int,
) -> torch.Tensor:
    """
    GPU/Triton stage 2: fused orders date filter, EXISTS probe, and small-group count.

    The kernel performs one coalesced scan of orders, probes the lineitem flag table,
    and atomically accumulates counts for the small fixed priority domain. This avoids
    materializing filtered orders, isin masks, and intermediate priority arrays.
    """
    counts = torch.zeros(num_priorities, dtype=torch.int64, device=o_orderkey.device)
    n_orders = int(o_orderkey.numel())
    if n_orders == 0 or num_priorities == 0:
        return counts

    grid = (triton.cdiv(n_orders, block_size),)
    _K._count_q4_orders_kernel[grid](
        o_orderkey,
        o_orderdate_days,
        o_priority_codes,
        late_flags,
        counts,
        int(date_lo_days),
        int(date_hi_days),
        n_orders,
        BLOCK_SIZE=block_size,
        NUM_PRIORITIES=num_priorities,
        num_warps=8,
    )
    return counts


def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_orderpriority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
    max_orderkey: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Execute the Q4 hot path on GPU with two Triton kernels.

    Kernel 1 builds an orderkey existence bitmap for late lineitems. Kernel 2 fuses
    orders date filtering, bitmap probing for SQL EXISTS, and priority counting.
    This is faster than the reference eager Torch plan because it avoids global
    unique/isin operations and removes large intermediate tensors.
    """
    late_flags = _launch_mark_late_orders(
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        max_orderkey,
        block_size,
    )
    return _launch_count_orders(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        late_flags,
        date_lo_days,
        date_hi_days,
        num_priorities,
        block_size,
    )


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
    block_size: int = 1024,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            o_orderpriority,
            count(*) AS order_count
        FROM
            orders
        WHERE
            o_orderdate >= CAST('1993-07-01' AS date)
            AND o_orderdate < CAST('1993-10-01' AS date)
            AND EXISTS (
                SELECT *
                FROM lineitem
                WHERE l_orderkey = o_orderkey
                  AND l_commitdate < l_receiptdate)
        GROUP BY
            o_orderpriority
        ORDER BY
            o_orderpriority;

    Description:
        TPC-H Q4. cuDF is used for table access, datetime-to-epoch-day conversion,
        and compact categorical encoding of the string priority column. The bulk
        relational hot path runs on GPU in Triton: one fused lineitem scan creates
        an orderkey bitmap for late lineitems, and one fused orders scan applies
        the date predicate, probes the bitmap for EXISTS, and counts by priority.
        This should be faster than the reference Torch plan because it replaces
        torch.unique + torch.isin and multiple materialized masks with bandwidth-
        efficient fused scans and a compact byte flag table.

    Params:
        tables (dict[str, cudf.DataFrame]): input TPC-H tables containing "orders"
            and "lineitem".
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
        block_size (int): Triton program block size for memory-bound scans.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    priority_codes_t, priority_categories = _priority_codes_and_categories(df_orders)
    num_priorities = len(priority_categories)

    o_orderkey_t = _int64_tensor(df_orders["o_orderkey"])
    o_orderdate_days_t = _datetime_days_tensor(df_orders["o_orderdate"])

    l_orderkey_t = _int64_tensor(df_lineitem["l_orderkey"])
    l_commitdate_days_t = _datetime_days_tensor(df_lineitem["l_commitdate"])
    l_receiptdate_days_t = _datetime_days_tensor(df_lineitem["l_receiptdate"])

    if len(df_orders) == 0 and len(df_lineitem) == 0:
        max_orderkey = 0
    elif len(df_orders) == 0:
        max_orderkey = int(df_lineitem["l_orderkey"].max())
    elif len(df_lineitem) == 0:
        max_orderkey = int(df_orders["o_orderkey"].max())
    else:
        max_orderkey = max(int(df_orders["o_orderkey"].max()), int(df_lineitem["l_orderkey"].max()))

    counts_t = _query_core(
        o_orderkey_t,
        o_orderdate_days_t,
        priority_codes_t,
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
        max_orderkey,
        block_size,
    )

    counts_host = counts_t.cpu().tolist()
    priority_strs = []
    order_counts = []
    for i, c in enumerate(counts_host):
        if c > 0:
            priority_strs.append(priority_categories[i])
            order_counts.append(int(c))

    result = cudf.DataFrame(
        {
            "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
            "order_count": cudf.Series(order_counts, dtype="int64"),
        }
    )
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
