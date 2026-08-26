import os
import tempfile
import importlib.util
import linecache
from typing import Any

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q1_group_reduce_kernel(
    rf_ptr,
    ls_ptr,
    qty_ptr,
    price_ptr,
    disc_ptr,
    tax_ptr,
    shipdate_ptr,
    sum_qty_ptr,
    sum_base_price_ptr,
    sum_disc_price_ptr,
    sum_charge_ptr,
    sum_disc_ptr,
    count_ptr,
    n_elements,
    shipdate_hi_days,
    RF_CARD: tl.constexpr,
    LS_CARD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=in_bounds, other=shipdate_hi_days + 1)
    keep_date = in_bounds & (shipdate <= shipdate_hi_days)

    rf = tl.load(rf_ptr + offs, mask=keep_date, other=-1)
    ls = tl.load(ls_ptr + offs, mask=keep_date, other=-1)

    qty = tl.load(qty_ptr + offs, mask=keep_date, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep_date, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep_date, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep_date, other=0.0)

    one_f64 = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    zero_f64 = tl.full((BLOCK_SIZE,), 0.0, tl.float64)
    one_i64 = tl.full((BLOCK_SIZE,), 1, tl.int64)
    zero_i64 = tl.full((BLOCK_SIZE,), 0, tl.int64)

    disc_price = price * (one_f64 - disc)
    charge = disc_price * (one_f64 + tax)

    for r in tl.static_range(0, RF_CARD):
        for s in tl.static_range(0, LS_CARD):
            gmask = keep_date & (rf == r) & (ls == s)
            gidx = r * LS_CARD + s

            block_sum_qty = tl.sum(tl.where(gmask, qty, zero_f64))
            block_sum_base_price = tl.sum(tl.where(gmask, price, zero_f64))
            block_sum_disc_price = tl.sum(tl.where(gmask, disc_price, zero_f64))
            block_sum_charge = tl.sum(tl.where(gmask, charge, zero_f64))
            block_sum_disc = tl.sum(tl.where(gmask, disc, zero_f64))
            block_count = tl.sum(tl.where(gmask, one_i64, zero_i64))

            tl.atomic_add(sum_qty_ptr + gidx, block_sum_qty, sem="relaxed")
            tl.atomic_add(sum_base_price_ptr + gidx, block_sum_base_price, sem="relaxed")
            tl.atomic_add(sum_disc_price_ptr + gidx, block_sum_disc_price, sem="relaxed")
            tl.atomic_add(sum_charge_ptr + gidx, block_sum_charge, sem="relaxed")
            tl.atomic_add(sum_disc_ptr + gidx, block_sum_disc, sem="relaxed")
            tl.atomic_add(count_ptr + gidx, block_count, sem="relaxed")
'''


def _load_kernels() -> Any:
    """Write Triton kernels to a real Python file and import them for validator-safe JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q1_triton_")
    path = os.path.join(tmpdir, "_q1_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q1_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("failed to create import specification for Triton kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_hi_days: int,
    rf_card: int,
    ls_card: int,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs the hot path on GPU with Triton: a single fused scan filters by ship date,
    computes Q1 projections in registers, and reduces into the small fixed
    returnflag/linestatus group space. This avoids the reference plan's materialized
    boolean masks, filtered column copies, torch.unique, and several scatter passes.
    """
    n_elements = int(l_quantity.numel())
    dense_groups = int(rf_card * ls_card)
    device = l_quantity.device

    sum_qty = torch.zeros(dense_groups, dtype=torch.float64, device=device)
    sum_base_price = torch.zeros(dense_groups, dtype=torch.float64, device=device)
    sum_disc_price = torch.zeros(dense_groups, dtype=torch.float64, device=device)
    sum_charge = torch.zeros(dense_groups, dtype=torch.float64, device=device)
    sum_disc = torch.zeros(dense_groups, dtype=torch.float64, device=device)
    count_order = torch.zeros(dense_groups, dtype=torch.int64, device=device)

    if n_elements == 0 or dense_groups == 0:
        return sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q1_group_reduce_kernel[grid](
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        sum_disc,
        count_order,
        n_elements,
        int(shipdate_hi_days),
        RF_CARD=int(rf_card),
        LS_CARD=int(ls_card),
        BLOCK_SIZE=int(block_size),
        num_warps=4,
    )
    return sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order


def _compact_outputs(
    sum_qty_dense: torch.Tensor,
    sum_base_price_dense: torch.Tensor,
    sum_disc_price_dense: torch.Tensor,
    sum_charge_dense: torch.Tensor,
    sum_disc_dense: torch.Tensor,
    count_dense: torch.Tensor,
    ls_card: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Performs tiny post-processing on GPU tensors after the Triton hot path:
    removes empty dense groups, derives averages, and decodes dense group indexes
    back to categorical code pairs. The data volume here is only the small
    group domain, not the lineitem table.
    """
    present = torch.nonzero(count_dense > 0, as_tuple=False).flatten().to(torch.int64)

    count_order = count_dense[present]
    sum_qty = sum_qty_dense[present]
    sum_base_price = sum_base_price_dense[present]
    sum_disc_price = sum_disc_price_dense[present]
    sum_charge = sum_charge_dense[present]
    sum_disc = sum_disc_dense[present]

    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f

    rf_out = torch.div(present, int(ls_card), rounding_mode="floor").to(torch.int64)
    ls_out = (present % int(ls_card)).to(torch.int64)

    return (
        rf_out,
        ls_out,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        avg_qty,
        avg_price,
        avg_disc,
        count_order,
    )


def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL:
        SELECT
            l_returnflag,
            l_linestatus,
            sum(l_quantity) AS sum_qty,
            sum(l_extendedprice) AS sum_base_price,
            sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
            sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
            avg(l_quantity) AS avg_qty,
            avg(l_extendedprice) AS avg_price,
            avg(l_discount) AS avg_disc,
            count(*) AS count_order
        FROM lineitem
        WHERE l_shipdate <= CAST('1998-09-02' AS date)
        GROUP BY l_returnflag, l_linestatus
        ORDER BY l_returnflag, l_linestatus;

    Description:
        TPC-H Q1 pricing summary report. cuDF is used for table access, datetime
        conversion, and categorical encoding/decoding of the two string group keys.
        The bulk lineitem scan runs in one fused Triton GPU kernel: it filters rows,
        computes discounted price and charge in registers, and performs per-block
        reductions into the small returnflag/linestatus group domain. This is faster
        than the eager PyTorch reference for the memory-bound hot path because it
        avoids materializing filtered columns and avoids multiple scatter/unique
        passes over the table.

    Params:
        tables: dictionary containing cudf.DataFrame "lineitem".
        shipdate_hi: inclusive upper-bound ship date string.
    """
    df_lineitem = tables["lineitem"]
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()
    rf_card = len(rf_categories)
    ls_card = len(ls_categories)

    l_returnflag_code_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    l_linestatus_code_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())

    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    (
        sum_qty_dense,
        sum_base_price_dense,
        sum_disc_price_dense,
        sum_charge_dense,
        sum_disc_dense,
        count_dense,
    ) = _query_core(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
        rf_card,
        ls_card,
    )

    (
        rf_out,
        ls_out,
        sum_qty,
        sum_base_price,
        sum_disc_price,
        sum_charge,
        avg_qty,
        avg_price,
        avg_disc,
        count_order,
    ) = _compact_outputs(
        sum_qty_dense,
        sum_base_price_dense,
        sum_disc_price_dense,
        sum_charge_dense,
        sum_disc_dense,
        count_dense,
        ls_card,
    )

    rf_out_host = rf_out.cpu().tolist()
    ls_out_host = ls_out.cpu().tolist()
    rf_strs = [rf_categories[int(i)] for i in rf_out_host]
    ls_strs = [ls_categories[int(i)] for i in ls_out_host]

    return cudf.DataFrame(
        {
            "l_returnflag": cudf.Series(rf_strs),
            "l_linestatus": cudf.Series(ls_strs),
            "sum_qty": sum_qty,
            "sum_base_price": sum_base_price,
            "sum_disc_price": sum_disc_price,
            "sum_charge": sum_charge,
            "avg_qty": avg_qty,
            "avg_price": avg_price,
            "avg_disc": avg_disc,
            "count_order": count_order,
        }
    )
