import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr_sum_qty", "out_ptr_sum_base_price", "out_ptr_sum_disc_price",
                   "out_ptr_sum_charge", "out_ptr_sum_disc", "out_ptr_count_order"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr, qty_ptr, price_ptr, disc_ptr, tax_ptr, shipdate_ptr,
    shipdate_hi, out_ptr_sum_qty, out_ptr_sum_base_price, out_ptr_sum_disc_price,
    out_ptr_sum_charge, out_ptr_sum_disc, out_ptr_count_order, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_hi + 1)
    rf = tl.load(rf_ptr + offs, mask=mask, other=0)
    ls = tl.load(ls_ptr + offs, mask=mask, other=0)
    keep = mask & (shipdate <= shipdate_hi)

    qty = tl.load(qty_ptr + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)

    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)

    group_key = rf * 3 + ls
    tl.atomic_add(out_ptr_sum_qty + group_key, tl.sum(qty, axis=0))
    tl.atomic_add(out_ptr_sum_base_price + group_key, tl.sum(price, axis=0))
    tl.atomic_add(out_ptr_sum_disc_price + group_key, tl.sum(disc_price, axis=0))
    tl.atomic_add(out_ptr_sum_charge + group_key, tl.sum(charge, axis=0))
    tl.atomic_add(out_ptr_sum_disc + group_key, tl.sum(disc, axis=0))
    tl.atomic_add(out_ptr_count_order + group_key, tl.sum((keep * 1).to(tl.int64), axis=0))
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q1_triton_")
    path = os.path.join(tmpdir, "_q1_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q1_kernels", path)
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
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    n = l_returnflag_code.numel()
    n_groups = 6

    device = l_returnflag_code.device
    sum_qty = torch.zeros(n_groups, dtype=torch.float64, device=device)
    sum_base_price = torch.zeros(n_groups, dtype=torch.float64, device=device)
    sum_disc_price = torch.zeros(n_groups, dtype=torch.float64, device=device)
    sum_charge = torch.zeros(n_groups, dtype=torch.float64, device=device)
    sum_disc = torch.zeros(n_groups, dtype=torch.float64, device=device)
    count_order = torch.zeros(n_groups, dtype=torch.int64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        l_returnflag_code, l_linestatus_code, l_quantity, l_extendedprice,
        l_discount, l_tax, l_shipdate_days,
        shipdate_hi_days,
        sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count_order,
        n,
    )

    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f

    rf_out = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64, device=device)
    ls_out = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64, device=device)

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
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    Description: TPC-H Q1 pricing summary report aggregated by return flag and line status.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]

    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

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
        rf_out, ls_out, sum_qty, sum_base_price, sum_disc_price,
        sum_charge, avg_qty, avg_price, avg_disc, count_order,
    ) = _query_core(
        l_returnflag_code_t,
        l_linestatus_code_t,
        l_quantity_t,
        l_extendedprice_t,
        l_discount_t,
        l_tax_t,
        l_shipdate_days_t,
        shipdate_hi_days,
    )

    mask = count_order > 0
    rf_out_valid = rf_out[mask]
    ls_out_valid = ls_out[mask]
    sum_qty_valid = sum_qty[mask]
    sum_base_price_valid = sum_base_price[mask]
    sum_disc_price_valid = sum_disc_price[mask]
    sum_charge_valid = sum_charge[mask]
    avg_qty_valid = avg_qty[mask]
    avg_price_valid = avg_price[mask]
    avg_disc_valid = avg_disc[mask]
    count_order_valid = count_order[mask]

    rf_strs = [rf_categories[int(rf)] for rf in rf_out_valid.cpu().tolist()]
    ls_strs = [ls_categories[int(ls)] for ls in ls_out_valid.cpu().tolist()]

    return cudf.DataFrame({
        "l_returnflag": rf_strs,
        "l_linestatus": ls_strs,
        "sum_qty": sum_qty_valid,
        "sum_base_price": sum_base_price_valid,
        "sum_disc_price": sum_disc_price_valid,
        "sum_charge": sum_charge_valid,
        "avg_qty": avg_qty_valid,
        "avg_price": avg_price_valid,
        "avg_disc": avg_disc_valid,
        "count_order": count_order_valid,
    })
