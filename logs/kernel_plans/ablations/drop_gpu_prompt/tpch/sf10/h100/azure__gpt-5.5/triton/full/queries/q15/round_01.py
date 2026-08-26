import os
import tempfile
import importlib.util
import linecache
from types import ModuleType

import torch
import triton
import cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q15_aggregate_kernel(
    supp_ptr,
    price_ptr,
    discount_ptr,
    shipdate_ptr,
    totals_ptr,
    present_ptr,
    n_line: tl.constexpr,
    date_lo,
    date_hi,
    supp_base,
    n_domain: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_line

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    supp = tl.load(supp_ptr + offs, mask=mask, other=supp_base - 1)
    grp = supp - supp_base

    keep0 = mask & (shipdate >= date_lo) & (shipdate < date_hi)
    keep = keep0 & (grp >= 0) & (grp < n_domain)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    revenue = price * (1.0 - discount)

    tl.atomic_add(totals_ptr + grp, revenue, sem="relaxed", mask=keep)
    tl.store(present_ptr + grp, 1, mask=keep)


@triton.jit
def _q15_max_stage1_kernel(
    totals_ptr,
    present_ptr,
    partial_ptr,
    n_domain: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_domain

    present = tl.load(present_ptr + offs, mask=mask, other=0)
    vals = tl.load(totals_ptr + offs, mask=mask, other=0.0)
    vals = tl.where(mask & (present != 0), vals, -float("inf"))

    m = tl.max(vals, axis=0)
    tl.store(partial_ptr + pid, m)


@triton.jit
def _q15_max_stage2_kernel(
    partial_ptr,
    max_ptr,
    n_partials: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_partials
    vals = tl.load(partial_ptr + offs, mask=mask, other=-float("inf"))
    m = tl.max(vals, axis=0)
    tl.store(max_ptr, m)


@triton.jit
def _q15_select_kernel(
    totals_ptr,
    present_ptr,
    max_ptr,
    sel_keys_ptr,
    sel_rev_ptr,
    count_ptr,
    supp_base,
    n_domain: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_domain

    present = tl.load(present_ptr + offs, mask=mask, other=0)
    total = tl.load(totals_ptr + offs, mask=mask, other=0.0)
    max_rev = tl.load(max_ptr)

    keep = mask & (present != 0) & (total == max_rev)
    slot = tl.atomic_add(count_ptr, 1, sem="relaxed", mask=keep)

    key = offs + supp_base
    tl.store(sel_keys_ptr + slot, key, mask=keep)
    tl.store(sel_rev_ptr + slot, total, mask=keep)
'''


def _load_kernels() -> ModuleType:
    """Write Triton JIT kernels to a real Python file and import them from disk."""
    tmpdir = tempfile.mkdtemp(prefix="q15_triton_")
    path = os.path.join(tmpdir, "_q15_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q15_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Could not create import spec for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _next_power_of_2(x: int) -> int:
    """Return the next power of two, with a minimum of one."""
    return 1 << max(0, x - 1).bit_length()


def _query_core(
    l_suppkey: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    supp_base: int,
    n_domain: int,
    agg_block_size: int = 1024,
    reduce_block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU/Triton core for TPC-H Q15 revenue.

    Runs the hot lineitem scan in one fused Triton pass: load supplier/date,
    apply the shipdate predicate in registers, conditionally load price/discount
    only for qualifying rows, compute revenue, and atomically aggregate into a
    dense supplier-key domain. Two small Triton reductions find the max revenue,
    then a Triton selection kernel emits the winning supplier keys/revenues.

    This avoids the reference eager PyTorch filter materialization, searchsorted,
    scatter intermediates, and multiple full-column passes.
    """
    n_line = int(l_suppkey.numel())
    device = l_suppkey.device

    totals = torch.zeros(n_domain, dtype=torch.float64, device=device)
    present = torch.zeros(n_domain, dtype=torch.int8, device=device)

    if n_line > 0 and n_domain > 0:
        grid_agg = (triton.cdiv(n_line, agg_block_size),)
        _K._q15_aggregate_kernel[grid_agg](
            l_suppkey,
            l_extendedprice,
            l_discount,
            l_shipdate_days,
            totals,
            present,
            n_line,
            shipdate_lo_days,
            shipdate_hi_days,
            supp_base,
            n_domain,
            BLOCK_SIZE=agg_block_size,
            num_warps=8,
        )

    n_partials = max(1, triton.cdiv(max(1, n_domain), reduce_block_size))
    partial = torch.empty(n_partials, dtype=torch.float64, device=device)
    max_rev = torch.empty(1, dtype=torch.float64, device=device)

    grid_max1 = (n_partials,)
    _K._q15_max_stage1_kernel[grid_max1](
        totals,
        present,
        partial,
        n_domain,
        BLOCK_SIZE=reduce_block_size,
        num_warps=8,
    )

    block2 = _next_power_of_2(n_partials)
    _K._q15_max_stage2_kernel[(1,)](
        partial,
        max_rev,
        n_partials,
        BLOCK_SIZE=block2,
        num_warps=8,
    )

    sel_keys = torch.empty(n_domain, dtype=torch.int64, device=device)
    sel_rev = torch.empty(n_domain, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.int64, device=device)

    grid_sel = (triton.cdiv(max(1, n_domain), reduce_block_size),)
    _K._q15_select_kernel[grid_sel](
        totals,
        present,
        max_rev,
        sel_keys,
        sel_rev,
        count,
        supp_base,
        n_domain,
        BLOCK_SIZE=reduce_block_size,
        num_warps=8,
    )

    count_i = int(count.item())
    return sel_keys[:count_i], sel_rev[:count_i]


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
      TPC-H Q15 — find supplier(s) with the top revenue in a date window.
      cuDF is used for table access, datetime-to-day preparation, and the final
      small join to supplier string columns. The hot path is a fused Triton GPU
      pipeline over lineitem: filter shipdate, compute revenue, aggregate by a
      dense supplier-key domain, reduce to the maximum, and select winners. This
      is faster than the reference because it avoids materializing filtered
      tensors and avoids sort/searchsorted/scatter passes over intermediate data.

    Params:
      tables (dict[str, cudf.DataFrame]): input TPC-H tables containing
        lineitem and supplier.
      shipdate_lo (str): inclusive lower shipdate bound.
      shipdate_hi (str): exclusive upper shipdate bound.
    """
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    if len(df_supplier) == 0:
        return cudf.DataFrame(
            {
                "s_suppkey": df_supplier["s_suppkey"].head(0),
                "s_name": df_supplier["s_name"].head(0),
                "s_address": df_supplier["s_address"].head(0),
                "s_phone": df_supplier["s_phone"].head(0),
                "total_revenue": cudf.Series([], dtype="float64"),
            }
        )

    supp_base = int(df_supplier["s_suppkey"].min())
    supp_max = int(df_supplier["s_suppkey"].max())
    n_domain = supp_max - supp_base + 1

    l_suppkey_t = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    sel_keys_t, sel_rev_t = _query_core(
        l_suppkey_t,
        l_price_t,
        l_disc_t,
        l_shipdate_days_t,
        shipdate_lo_days,
        shipdate_hi_days,
        supp_base,
        n_domain,
    )

    if int(sel_keys_t.numel()) == 0:
        return cudf.DataFrame(
            {
                "s_suppkey": df_supplier["s_suppkey"].head(0),
                "s_name": df_supplier["s_name"].head(0),
                "s_address": df_supplier["s_address"].head(0),
                "s_phone": df_supplier["s_phone"].head(0),
                "total_revenue": cudf.Series(sel_rev_t),
            }
        )

    revenue_df = cudf.DataFrame(
        {
            "s_suppkey": cudf.Series(sel_keys_t),
            "total_revenue": cudf.Series(sel_rev_t),
        }
    )

    supplier_cols = df_supplier[["s_suppkey", "s_name", "s_address", "s_phone"]]
    out = supplier_cols.merge(revenue_df, on="s_suppkey", how="inner")
    out = out.sort_values("s_suppkey").reset_index(drop=True)

    return out[["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]]
