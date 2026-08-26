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

# Q1 fused kernel:
# - Filter by l_shipdate <= shipdate_hi_days
# - Compute disc_price, charge in registers
# - Reduce into a small fixed group table (NSLOTS slots, rf*4 + ls)
# - Per-block reduction via tl.sum over masked values, atomic_add to global
#
# We pick NSLOTS=16 (rf in [0..3], ls in [0..3]) which is the realistic Q1 cardinality.
# Reference unique_keys = rf*256 + ls; with ls<4 our slot encoding rf*4+ls preserves order.

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_SIZE": 16384}, num_warps=8, num_stages=2),
    ],
    key=["n_elements"],
    reset_to_zero=["sum_qty_ptr", "sum_base_ptr", "sum_disc_price_ptr",
                   "sum_charge_ptr", "sum_disc_ptr", "count_ptr"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr,
    qty_ptr, price_ptr, disc_ptr, tax_ptr,
    shipdate_ptr,
    shipdate_hi,
    sum_qty_ptr, sum_base_ptr, sum_disc_price_ptr,
    sum_charge_ptr, sum_disc_ptr, count_ptr,
    n_elements,
    NSLOTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=2147483647)
    keep = mask & (shipdate <= shipdate_hi)

    rf = tl.load(rf_ptr + offs, mask=keep, other=0).to(tl.int32)
    ls = tl.load(ls_ptr + offs, mask=keep, other=0).to(tl.int32)
    slot = rf * 4 + ls  # NSLOTS=16

    qty = tl.load(qty_ptr + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)

    one_minus_disc = 1.0 - disc
    disc_price = price * one_minus_disc
    charge = disc_price * (1.0 + tax)

    keep_f = keep.to(tl.float64)
    qty_v = qty * keep_f
    price_v = price * keep_f
    dp_v = disc_price * keep_f
    ch_v = charge * keep_f
    disc_v = disc * keep_f

    for g in tl.static_range(0, NSLOTS):
        m = (slot == g) & keep
        s_qty = tl.sum(tl.where(m, qty_v, 0.0))
        s_base = tl.sum(tl.where(m, price_v, 0.0))
        s_dp = tl.sum(tl.where(m, dp_v, 0.0))
        s_ch = tl.sum(tl.where(m, ch_v, 0.0))
        s_disc = tl.sum(tl.where(m, disc_v, 0.0))
        cnt = tl.sum(m.to(tl.int64))

        if cnt != 0:
            tl.atomic_add(sum_qty_ptr + g, s_qty)
            tl.atomic_add(sum_base_ptr + g, s_base)
            tl.atomic_add(sum_disc_price_ptr + g, s_dp)
            tl.atomic_add(sum_charge_ptr + g, s_ch)
            tl.atomic_add(sum_disc_ptr + g, s_disc)
            tl.atomic_add(count_ptr + g, cnt)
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

_NSLOTS = 16  # rf*4 + ls; TPC-H Q1 has at most 4 distinct rf and 2 distinct ls.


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
    """
    Single fused Triton pass: filter -> project -> reduce into 16 fixed group slots
    (rf*4+ls). Replaces the eager multi-pass torch path (mask gather + 6 scatter_add).
    Memory-bound: each row's columns read once, no large temporaries.
    """
    device = l_extendedprice.device
    n = l_extendedprice.numel()

    sum_qty = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    sum_base = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    sum_disc_price = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    sum_charge = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    sum_disc = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    count = torch.zeros(_NSLOTS, dtype=torch.int64, device=device)

    rf_i32 = l_returnflag_code if l_returnflag_code.dtype == torch.int32 else l_returnflag_code.to(torch.int32)
    ls_i32 = l_linestatus_code if l_linestatus_code.dtype == torch.int32 else l_linestatus_code.to(torch.int32)
    sd_i32 = l_shipdate_days if l_shipdate_days.dtype == torch.int32 else l_shipdate_days.to(torch.int32)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        rf_i32, ls_i32,
        l_quantity, l_extendedprice, l_discount, l_tax,
        sd_i32,
        int(shipdate_hi_days),
        sum_qty, sum_base, sum_disc_price,
        sum_charge, sum_disc, count,
        n,
        NSLOTS=_NSLOTS,
    )

    nonempty_idx = torch.nonzero(count > 0, as_tuple=False).squeeze(1)

    rf_out = (nonempty_idx // 4).to(torch.int64)
    ls_out = (nonempty_idx % 4).to(torch.int64)

    sum_qty_out = sum_qty[nonempty_idx]
    sum_base_price_out = sum_base[nonempty_idx]
    sum_disc_price_out = sum_disc_price[nonempty_idx]
    sum_charge_out = sum_charge[nonempty_idx]
    sum_disc_out = sum_disc[nonempty_idx]
    count_out = count[nonempty_idx]

    count_f = count_out.to(torch.float64)
    avg_qty = sum_qty_out / count_f
    avg_price = sum_base_price_out / count_f
    avg_disc = sum_disc_out / count_f

    return (
        rf_out,
        ls_out,
        sum_qty_out,
        sum_base_price_out,
        sum_disc_price_out,
        sum_charge_out,
        avg_qty,
        avg_price,
        avg_disc,
        count_out,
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

    rf_out_host = rf_out.cpu().tolist()
    ls_out_host = ls_out.cpu().tolist()
    rf_strs = [rf_categories[i] for i in rf_out_host]
    ls_strs = [ls_categories[i] for i in ls_out_host]

    return cudf.DataFrame({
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
    })
