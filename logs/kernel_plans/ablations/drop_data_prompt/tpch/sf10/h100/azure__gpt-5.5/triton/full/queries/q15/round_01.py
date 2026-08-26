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
def _q15_aggregate_dense_kernel(
    l_suppkey_ptr,
    l_extendedprice_ptr,
    l_discount_ptr,
    l_shipdate_days_ptr,
    totals_ptr,
    present_ptr,
    shipdate_lo_days,
    shipdate_hi_days,
    min_suppkey,
    max_suppkey,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_elements

    shipdate = tl.load(l_shipdate_days_ptr + offs, mask=in_bounds, other=shipdate_hi_days)
    keep_date = in_bounds & (shipdate >= shipdate_lo_days) & (shipdate < shipdate_hi_days)

    suppkey = tl.load(l_suppkey_ptr + offs, mask=keep_date, other=0)
    keep = keep_date & (suppkey >= min_suppkey) & (suppkey <= max_suppkey)

    price = tl.load(l_extendedprice_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(l_discount_ptr + offs, mask=keep, other=0.0)
    revenue = price * (1.0 - discount)

    dense_idx = suppkey - min_suppkey
    tl.atomic_add(totals_ptr + dense_idx, revenue, mask=keep)
    tl.store(present_ptr + dense_idx, tl.full((BLOCK_SIZE,), 1, tl.uint8), mask=keep)
'''


def _load_kernels() -> ModuleType:
    """
    Write Triton kernels to a real temporary Python file and import them from disk.

    Triton JIT compilation runs from the imported on-disk module, which is required
    when this host module itself is loaded dynamically by the validator.
    """
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path = os.path.join(tmpdir, "_q15_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q15_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K: ModuleType = _load_kernels()


def _launch_q15_dense(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    totals_dense: torch.Tensor,
    present_dense: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    min_suppkey: int,
    max_suppkey: int,
    block_size: int = 1024,
) -> None:
    """
    Run the fused Triton GPU scan for Q15 revenue aggregation.

    The kernel performs date filtering, conditional revenue-column loads, revenue
    projection, and atomic per-supplier accumulation in one pass over lineitem.
    This targets the memory-bound hot path by avoiding separate Torch masks,
    filtered temporaries, searchsorted, and scatter-add passes.
    """
    n_elements = int(l_suppkey.numel())
    if n_elements == 0:
        return
    grid = (triton.cdiv(n_elements, block_size),)
    _K._q15_aggregate_dense_kernel[grid](
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        totals_dense,
        present_dense,
        shipdate_lo_days,
        shipdate_hi_days,
        min_suppkey,
        max_suppkey,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )


def _query_core_reference_fallback(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Correctness fallback for pathological sparse supplier-key ranges.

    This runs with Torch tensor operators on GPU and mirrors the reference plan.
    The normal TPC-H dense-key hot path uses the fused Triton kernel instead.
    """
    n_sup = int(s_suppkey.numel())
    if n_sup == 0:
        empty_idx = torch.empty(0, dtype=torch.int64, device=s_suppkey.device)
        empty_rev = torch.empty(0, dtype=torch.float64, device=s_suppkey.device)
        return empty_idx, s_suppkey[empty_idx], empty_rev

    mask = (l_shipdate_days >= shipdate_lo_days) & (l_shipdate_days < shipdate_hi_days)
    suppkey_f = l_suppkey[mask]
    revenue_f = l_extendedprice[mask] * (1.0 - l_discount[mask])

    if int(suppkey_f.numel()) == 0:
        empty_idx = torch.empty(0, dtype=torch.int64, device=s_suppkey.device)
        empty_rev = torch.empty(0, dtype=torch.float64, device=s_suppkey.device)
        return empty_idx, s_suppkey[empty_idx], empty_rev

    sorted_s, sort_idx = torch.sort(s_suppkey)
    pos = torch.searchsorted(sorted_s, suppkey_f)
    valid = (pos < sorted_s.numel()) & (sorted_s[pos.clamp(max=sorted_s.numel() - 1)] == suppkey_f)
    pos = pos[valid]
    revenue_f = revenue_f[valid]

    if int(pos.numel()) == 0:
        empty_idx = torch.empty(0, dtype=torch.int64, device=s_suppkey.device)
        empty_rev = torch.empty(0, dtype=torch.float64, device=s_suppkey.device)
        return empty_idx, s_suppkey[empty_idx], empty_rev

    totals_sorted = torch.zeros(n_sup, dtype=torch.float64, device=s_suppkey.device)
    totals_sorted.scatter_add_(0, pos, revenue_f)

    totals = torch.empty_like(totals_sorted)
    totals[sort_idx] = totals_sorted

    present_sorted = torch.zeros(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present_sorted.scatter_(0, pos, torch.ones_like(pos, dtype=torch.bool))
    present = torch.empty(n_sup, dtype=torch.bool, device=s_suppkey.device)
    present[sort_idx] = present_sorted

    max_rev = totals[present].max()
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]
    return sel_idx, s_suppkey[sel_idx], totals[sel_idx]


def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    s_suppkey: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute Q15 supplier winners on GPU.

    The hot path assumes the usual TPC-H supplier domain: positive, compact
    supplier keys. It allocates a dense supplier-key accumulator and uses one
    fused Triton pass over lineitem for filter/project/group aggregation. Small
    supplier-domain post-processing uses GPU tensor gathers/reductions to find
    the maximum and sort selected supplier keys.
    """
    n_sup = int(s_suppkey.numel())
    if n_sup == 0:
        empty_idx = torch.empty(0, dtype=torch.int64, device=s_suppkey.device)
        empty_rev = torch.empty(0, dtype=torch.float64, device=s_suppkey.device)
        return empty_idx, s_suppkey[empty_idx], empty_rev

    min_suppkey = int(torch.min(s_suppkey).item())
    max_suppkey = int(torch.max(s_suppkey).item())
    dense_size = max_suppkey - min_suppkey + 1

    dense_limit = min(50_000_000, max(4 * n_sup + 1024, 1_000_000))
    if dense_size <= 0 or dense_size > dense_limit:
        return _query_core_reference_fallback(
            l_suppkey,
            l_extendedprice,
            l_discount,
            l_shipdate_days,
            s_suppkey,
            shipdate_lo_days,
            shipdate_hi_days,
        )

    totals_dense = torch.zeros(dense_size, dtype=torch.float64, device=s_suppkey.device)
    present_dense = torch.zeros(dense_size, dtype=torch.uint8, device=s_suppkey.device)

    _launch_q15_dense(
        l_suppkey,
        l_extendedprice,
        l_discount,
        l_shipdate_days,
        totals_dense,
        present_dense,
        shipdate_lo_days,
        shipdate_hi_days,
        min_suppkey,
        max_suppkey,
    )

    supplier_offsets = s_suppkey - min_suppkey
    totals = totals_dense[supplier_offsets]
    present = present_dense[supplier_offsets].to(torch.bool)

    if not bool(torch.any(present).item()):
        empty_idx = torch.empty(0, dtype=torch.int64, device=s_suppkey.device)
        empty_rev = torch.empty(0, dtype=torch.float64, device=s_suppkey.device)
        return empty_idx, s_suppkey[empty_idx], empty_rev

    max_rev = totals[present].max()
    sel_mask = present & (totals == max_rev)
    sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)

    sel_keys = s_suppkey[sel_idx]
    order = torch.argsort(sel_keys)
    sel_idx = sel_idx[order]

    return sel_idx, s_suppkey[sel_idx], totals[sel_idx]


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_lo: str = "1996-01-01",
    shipdate_hi: str = "1996-04-01",
) -> cudf.DataFrame:
    """
    SQL:
      WITH revenue AS (
        SELECT l_suppkey AS supplier_no,
               SUM(l_extendedprice * (1 - l_discount)) AS total_revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '1996-01-01'
          AND l_shipdate < DATE '1996-04-01'
        GROUP BY l_suppkey
      )
      SELECT s_suppkey, s_name, s_address, s_phone, total_revenue
      FROM supplier, revenue
      WHERE s_suppkey = supplier_no
        AND total_revenue = (SELECT MAX(total_revenue) FROM revenue)
      ORDER BY s_suppkey;

    Description:
      TPC-H Q15 — find supplier(s) with the highest revenue in the requested
      shipdate window. cuDF supplies table access, string-column gathering, and
      final DataFrame construction. The bulk lineitem filter/project/aggregate
      runs in a fused Triton GPU kernel over dense supplier keys, reducing HBM
      traffic and temporary tensors versus eager Torch mask, searchsorted, and
      scatter-add stages. Supplier post-processing is small and remains on GPU
      tensors before cuDF gathers the selected supplier string columns.

    Params:
      tables: Mapping containing cuDF DataFrames "lineitem" and "supplier".
      shipdate_lo (str): Inclusive lower shipdate bound.
      shipdate_hi (str): Exclusive upper shipdate bound.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    s_suppkey_t = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)

    sel_idx_t, _, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        s_suppkey_t,
        shipdate_lo_days,
        shipdate_hi_days,
    )

    sel_idx_series = cudf.Series(sel_idx_t)
    supplier_sel = df_supplier.iloc[sel_idx_series].reset_index(drop=True)

    return cudf.DataFrame(
        {
            "s_suppkey": supplier_sel["s_suppkey"],
            "s_name": supplier_sel["s_name"],
            "s_address": supplier_sel["s_address"],
            "s_phone": supplier_sel["s_phone"],
            "total_revenue": cudf.Series(sel_rev_t),
        }
    )
