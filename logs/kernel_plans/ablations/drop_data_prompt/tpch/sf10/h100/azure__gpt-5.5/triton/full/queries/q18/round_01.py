import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q18_sorted_segment_big_orders_kernel(
    keys_ptr,
    qty_ptr,
    out_keys_ptr,
    out_sums_ptr,
    mask_ptr,
    bad_ptr,
    thresh_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    MAX_RUN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_elements

    key = tl.load(keys_ptr + offs, mask=valid, other=0)
    has_next = offs + 1 < n_elements
    next_key = tl.load(keys_ptr + offs + 1, mask=valid & has_next, other=key + 1)

    is_end = valid & ((offs == (n_elements - 1)) | (key != next_key))
    decrease = valid & has_next & (key > next_key)

    far_idx = offs - MAX_RUN
    has_far = offs >= MAX_RUN
    far_key = tl.load(keys_ptr + far_idx, mask=is_end & has_far, other=key + 1)
    overflow = is_end & has_far & (far_key == key)

    bad_lane = decrease | overflow
    bad_count = tl.sum(tl.where(bad_lane, 1, 0))
    tl.atomic_add(bad_ptr, bad_count)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    for j in tl.static_range(0, MAX_RUN):
        idx = offs - j
        has_idx = offs >= j
        k = tl.load(keys_ptr + idx, mask=is_end & has_idx, other=key + 1)
        same = is_end & has_idx & (k == key)
        q = tl.load(qty_ptr + idx, mask=same, other=0.0)
        acc += tl.where(same, q, 0.0)

    threshold = tl.load(thresh_ptr)
    keep = is_end & (acc > threshold) & (overflow == False)

    tl.store(mask_ptr + offs, keep, mask=valid)
    tl.store(out_keys_ptr + offs, key, mask=keep)
    tl.store(out_sums_ptr + offs, acc, mask=keep)


@triton.jit
def _q18_threshold_mask_kernel(
    sums_ptr,
    mask_ptr,
    thresh_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_elements

    threshold = tl.load(thresh_ptr)
    sums = tl.load(sums_ptr + offs, mask=valid, other=0.0)
    keep = valid & (sums > threshold)

    tl.store(mask_ptr + offs, keep, mask=valid)
'''


def _load_kernels() -> Any:
    """Writes Triton kernels to a real Python file and imports them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q18_triton_")
    path = os.path.join(tmpdir, "_q18_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q18_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_sorted_segment_big_orders(
    l_orderkey: torch.Tensor,
    l_quantity: torch.Tensor,
    qty_threshold: float,
    block_size: int,
    max_run: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU/Triton path: assumes lineitem rows are sorted by l_orderkey, as in standard TPC-H
    data generation. One fused Triton pass detects segment ends, sums each short order
    segment in registers, applies the HAVING threshold, and emits a boolean mask. It avoids
    the reference PyTorch unique/scatter temporary traffic and is faster for the memory-bound
    lineitem scan. A bad flag detects unsorted input or segments longer than max_run.
    """
    n = int(l_orderkey.numel())
    out_keys = torch.empty((n,), dtype=torch.int64, device=l_orderkey.device)
    out_sums = torch.empty((n,), dtype=torch.float64, device=l_quantity.device)
    mask = torch.empty((n,), dtype=torch.bool, device=l_orderkey.device)
    bad = torch.zeros((1,), dtype=torch.int32, device=l_orderkey.device)
    threshold = torch.tensor([float(qty_threshold)], dtype=torch.float64, device=l_quantity.device)

    if n == 0:
        return out_keys, out_sums, mask, bad

    grid = (triton.cdiv(n, block_size),)
    _K._q18_sorted_segment_big_orders_kernel[grid](
        l_orderkey,
        l_quantity,
        out_keys,
        out_sums,
        mask,
        bad,
        threshold,
        n,
        BLOCK_SIZE=block_size,
        MAX_RUN=max_run,
        num_warps=8,
    )
    return out_keys, out_sums, mask, bad


def _launch_threshold_mask(
    sums: torch.Tensor,
    qty_threshold: float,
    block_size: int,
) -> torch.Tensor:
    """
    GPU/Triton fallback filter: after cuDF performs the high-cardinality groupby, this
    single coalesced Triton pass applies HAVING sum(l_quantity) > threshold without creating
    intermediate PyTorch masks.
    """
    n = int(sums.numel())
    mask = torch.empty((n,), dtype=torch.bool, device=sums.device)
    if n == 0:
        return mask

    threshold = torch.tensor([float(qty_threshold)], dtype=torch.float64, device=sums.device)
    grid = (triton.cdiv(n, block_size),)
    _K._q18_threshold_mask_kernel[grid](
        sums,
        mask,
        threshold,
        n,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return mask


def _empty_big_orders_like(df_lineitem: cudf.DataFrame) -> cudf.DataFrame:
    """cuDF helper: builds an empty qualifying-order table with reference-compatible dtypes."""
    out = cudf.DataFrame()
    out["o_orderkey"] = df_lineitem["l_orderkey"].head(0).astype("int64")
    out["sum_qty"] = df_lineitem["l_quantity"].head(0).astype("float64")
    return out


def _build_big_orders_cudf_groupby(
    df_lineitem: cudf.DataFrame,
    qty_threshold: float,
    block_size: int,
) -> cudf.DataFrame:
    """
    Hybrid fallback: cuDF performs the general high-cardinality GROUP BY for arbitrary input
    order, then Triton performs the threshold filter in one GPU pass. This preserves correctness
    when the sorted-segment fast path is not applicable.
    """
    if len(df_lineitem) == 0:
        return _empty_big_orders_like(df_lineitem)

    df_work = cudf.DataFrame()
    df_work["l_orderkey"] = df_lineitem["l_orderkey"].astype("int64")
    df_work["l_quantity"] = df_lineitem["l_quantity"].astype("float64")

    df_grouped = (
        df_work.groupby("l_orderkey", sort=False)
        .agg({"l_quantity": "sum"})
        .reset_index()
        .rename(columns={"l_orderkey": "o_orderkey", "l_quantity": "sum_qty"})
    )

    sums_t = torch.as_tensor(df_grouped["sum_qty"].to_cupy(), dtype=torch.float64)
    keep_t = _launch_threshold_mask(sums_t, qty_threshold, block_size)
    return df_grouped[cudf.Series(keep_t)].reset_index(drop=True)


def _build_big_orders(
    df_lineitem: cudf.DataFrame,
    qty_threshold: float,
    use_sorted_lineitem_fast_path: bool,
    block_size: int,
    max_run: int,
) -> cudf.DataFrame:
    """
    Builds the derived table (o_orderkey, sum_qty). The preferred path is a fused Triton
    sorted-segment aggregate+filter, which is bandwidth-efficient for TPC-H lineitem layout.
    If validation detects non-monotonic keys or long segments, it falls back to the fully
    general cuDF groupby plus Triton threshold mask.
    """
    n = len(df_lineitem)
    if n == 0:
        return _empty_big_orders_like(df_lineitem)

    if not use_sorted_lineitem_fast_path:
        return _build_big_orders_cudf_groupby(df_lineitem, qty_threshold, block_size)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)

    out_keys_t, out_sums_t, keep_t, bad_t = _launch_sorted_segment_big_orders(
        l_orderkey_t,
        l_quantity_t,
        qty_threshold,
        block_size,
        max_run,
    )

    if int(bad_t.item()) != 0:
        return _build_big_orders_cudf_groupby(df_lineitem, qty_threshold, block_size)

    df_candidates = cudf.DataFrame(
        {
            "o_orderkey": cudf.Series(out_keys_t),
            "sum_qty": cudf.Series(out_sums_t),
        }
    )
    return df_candidates[cudf.Series(keep_t)].reset_index(drop=True)


def run_query(
    tables: dict[str, cudf.DataFrame],
    qty_threshold: float = 300.0,
    limit: int = 100,
    use_sorted_lineitem_fast_path: bool = True,
    block_size: int = 256,
    max_run: int = 16,
) -> cudf.DataFrame:
    """
    SQL:
      SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity)
      FROM customer, orders, lineitem
      WHERE o_orderkey IN (
          SELECT l_orderkey
          FROM lineitem
          GROUP BY l_orderkey
          HAVING sum(l_quantity) > 300)
        AND c_custkey = o_custkey
        AND o_orderkey = l_orderkey
      GROUP BY c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice
      ORDER BY o_totalprice DESC, o_orderdate
      LIMIT 100;

    Description:
      TPC-H Q18 — finds the top customers with the largest-quantity orders. The hot
      lineitem aggregation uses Triton on the GPU: for standard sorted TPC-H lineitem
      layout, one fused kernel detects order segments, accumulates l_quantity in fp64,
      and applies the HAVING threshold, avoiding the reference PyTorch unique/scatter
      pipeline and its extra temporary traffic. If input is not sorted or segments exceed
      max_run, a correctness-preserving fallback uses cuDF for the general groupby and a
      Triton GPU pass for threshold filtering. cuDF handles joins, strings, dates, and the
      final ORDER BY/LIMIT.

    Params:
      tables (dict[str, cudf.DataFrame]): input cuDF tables: customer, orders, lineitem.
      qty_threshold (float): HAVING threshold for sum(l_quantity).
      limit (int): number of rows to return.
      use_sorted_lineitem_fast_path (bool): enable fused Triton sorted-segment path.
      block_size (int): Triton program tile size.
      max_run (int): maximum lineitems per order for the sorted fast path before fallback.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    df_big = _build_big_orders(
        df_lineitem,
        float(qty_threshold),
        bool(use_sorted_lineitem_fast_path),
        int(block_size),
        int(max_run),
    )

    orders_filtered = df_orders.merge(
        df_big,
        left_on="o_orderkey",
        right_on="o_orderkey",
        how="inner",
    )

    joined = orders_filtered.merge(
        df_customer[["c_custkey", "c_name"]],
        left_on="o_custkey",
        right_on="c_custkey",
        how="inner",
    )

    joined = joined.sort_values(
        by=["o_totalprice", "o_orderdate"],
        ascending=[False, True],
    ).head(limit)

    result = cudf.DataFrame(
        {
            "c_name": joined["c_name"].reset_index(drop=True),
            "c_custkey": joined["c_custkey"].reset_index(drop=True),
            "o_orderkey": joined["o_orderkey"].reset_index(drop=True),
            "o_orderdate": joined["o_orderdate"].reset_index(drop=True),
            "o_totalprice": joined["o_totalprice"].reset_index(drop=True),
            "sum(l_quantity)": joined["sum_qty"].reset_index(drop=True),
        }
    )
    return result
