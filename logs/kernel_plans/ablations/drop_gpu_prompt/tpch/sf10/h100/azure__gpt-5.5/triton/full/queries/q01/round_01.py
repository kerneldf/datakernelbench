import os
import tempfile
import importlib.util
import linecache
from types import ModuleType
from typing import Any

import torch
import triton
import cudf
import pandas as pd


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
    date_hi,
    sum_qty_ptr,
    sum_base_price_ptr,
    sum_disc_price_ptr,
    sum_charge_ptr,
    sum_disc_ptr,
    count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    N_GROUPS: tl.constexpr,
    N_LS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=valid, other=date_hi + 1)
    keep_date = valid & (shipdate <= date_hi)

    rf = tl.load(rf_ptr + offs, mask=keep_date, other=-1)
    ls = tl.load(ls_ptr + offs, mask=keep_date, other=-1)

    qty = tl.load(qty_ptr + offs, mask=keep_date, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep_date, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep_date, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep_date, other=0.0)

    one = tl.full((BLOCK_SIZE,), 1.0, tl.float64)
    zero = tl.full((BLOCK_SIZE,), 0.0, tl.float64)

    disc_price = price * (one - disc)
    charge = disc_price * (one + tax)
    group_key = rf * N_LS + ls

    for g in tl.static_range(0, N_GROUPS):
        gmask = keep_date & (group_key == g)

        sum_qty_v = tl.sum(tl.where(gmask, qty, zero))
        sum_base_price_v = tl.sum(tl.where(gmask, price, zero))
        sum_disc_price_v = tl.sum(tl.where(gmask, disc_price, zero))
        sum_charge_v = tl.sum(tl.where(gmask, charge, zero))
        sum_disc_v = tl.sum(tl.where(gmask, disc, zero))
        cnt_v = tl.sum(tl.where(gmask, 1, 0)).to(tl.int64)

        tl.atomic_add(sum_qty_ptr + g, sum_qty_v, sem="relaxed")
        tl.atomic_add(sum_base_price_ptr + g, sum_base_price_v, sem="relaxed")
        tl.atomic_add(sum_disc_price_ptr + g, sum_disc_price_v, sem="relaxed")
        tl.atomic_add(sum_charge_ptr + g, sum_charge_v, sem="relaxed")
        tl.atomic_add(sum_disc_ptr + g, sum_disc_v, sem="relaxed")
        tl.atomic_add(count_ptr + g, cnt_v, sem="relaxed")
'''


def _load_kernels() -> ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q1_triton_")
    path = os.path.join(tmpdir, "_q1_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q1_triton_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton kernel module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q1_reduce(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_hi_days: int,
    n_rf: int,
    n_ls: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the bulk TPC-H Q1 scan in Triton on the GPU.

    The kernel fuses date filtering, arithmetic projections, and small fixed-cardinality
    GROUP BY reduction into one pass over lineitem. It avoids materializing filtered
    columns, masks, inverse indices, and per-row group keys used by eager PyTorch.
    """
    n_elements = int(l_quantity.numel())
    n_groups = int(n_rf * n_ls)
    device = l_quantity.device

    sum_qty = torch.zeros(n_groups, dtype=torch.float64, device=device)
    sum_base_price = torch.zeros(n_groups, dtype=torch.float64, device=device)
    sum_disc_price = torch.zeros(n_groups, dtype=torch.float64, device=device)
    sum_charge = torch.zeros(n_groups, dtype=torch.float64, device=device)
    sum_disc = torch.zeros(n_groups, dtype=torch.float64, device=device)
    count_order = torch.zeros(n_groups, dtype=torch.int64, device=device)

    if n_elements > 0 and n_groups > 0:
        grid = (triton.cdiv(n_elements, block_size),)
        _K._q1_group_reduce_kernel[grid](
            l_returnflag_code,
            l_linestatus_code,
            l_quantity,
            l_extendedprice,
            l_discount,
            l_tax,
            l_shipdate_days,
            int(shipdate_hi_days),
            sum_qty,
            sum_base_price,
            sum_disc_price,
            sum_charge,
            sum_disc,
            count_order,
            n_elements,
            BLOCK_SIZE=block_size,
            N_GROUPS=n_groups,
            N_LS=int(n_ls),
        )

    return sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order


def _query_core(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_hi_days: int,
    n_rf: int,
    n_ls: int,
    block_size: int = 2048,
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
    Execute the GPU tensor core of Q1.

    Triton performs the hot scan/reduce. PyTorch is used only for the tiny final
    compaction, averages, and group-code decoding over at most a handful of groups.
    """
    (
        sum_qty_all,
        sum_base_price_all,
        sum_disc_price_all,
        sum_charge_all,
        sum_disc_all,
        count_all,
    ) = _launch_q1_reduce(
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        shipdate_hi_days,
        n_rf,
        n_ls,
        block_size,
    )

    present = torch.nonzero(count_all > 0, as_tuple=False).flatten()
    sum_qty = sum_qty_all[present]
    sum_base_price = sum_base_price_all[present]
    sum_disc_price = sum_disc_price_all[present]
    sum_charge = sum_charge_all[present]
    sum_disc = sum_disc_all[present]
    count_order = count_all[present]

    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f

    rf_out = torch.div(present, int(n_ls), rounding_mode="floor").to(torch.int64)
    ls_out = (present - rf_out * int(n_ls)).to(torch.int64)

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


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_hi: str = "1998-09-02",
    block_size: int = 2048,
) -> cudf.DataFrame:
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
        TPC-H Q1 pricing summary report. cuDF handles table access, datetime-to-day
        conversion, and string categorical encoding. The hot path runs in one fused
        Triton GPU kernel that scans lineitem once, applies the shipdate predicate,
        computes discounted price and charge in registers, and reduces into the small
        returnflag/linestatus group set. This is faster than the reference eager
        PyTorch plan because it avoids materializing filtered columns, inverse group
        arrays, unique keys, and multiple scatter_add passes over HBM.

    Params:
        tables: dictionary containing the cuDF DataFrame "lineitem".
        shipdate_hi: inclusive upper-bound ship date as a string.
        block_size: Triton block size for the fused scan/reduce kernel.
    """
    df_lineitem = tables["lineitem"]
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")

    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()
    n_rf = len(rf_categories)
    n_ls = len(ls_categories)

    l_returnflag_code_t = torch.as_tensor(
        rf_codes.cat.codes.astype("int32").to_cupy(),
        dtype=torch.int32,
    )
    l_linestatus_code_t = torch.as_tensor(
        ls_codes.cat.codes.astype("int32").to_cupy(),
        dtype=torch.int32,
    )
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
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
    ) = _query_core(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
        n_rf,
        n_ls,
        block_size,
    )

    rf_out_host = rf_out.cpu().tolist()
    ls_out_host = ls_out.cpu().tolist()
    rf_strs = [rf_categories[int(i)] for i in rf_out_host]
    ls_strs = [ls_categories[int(i)] for i in ls_out_host]

    return cudf.DataFrame(
        {
            "l_returnflag": cudf.Series(rf_strs),
            "l_linestatus": cudf.Series(ls_strs),
            "sum_qty": cudf.Series(sum_qty),
            "sum_base_price": cudf.Series(sum_base_price),
            "sum_disc_price": cudf.Series(sum_disc_price),
            "sum_charge": cudf.Series(sum_charge),
            "avg_qty": cudf.Series(avg_qty),
            "avg_price": cudf.Series(avg_price),
            "avg_disc": cudf.Series(avg_disc),
            "count_order": cudf.Series(count_order),
        }
    )
