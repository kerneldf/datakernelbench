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
# - Compute disc_price = price*(1-disc), charge = disc_price*(1+tax)
# - Encode group as rf*8 + ls (max 6 groups; we use 16-slot table for safety)
# - Per-block accumulators for 6 sums + 1 count per group, then atomic_add to global
#
# 16 group slots * (5 sums + 1 count) = 96 fp64 accumulators per block
# All reductions in fp64 to match reference precision.

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=4),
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
    # Encode group: rf*8 + ls. With rf,ls < 8 => slot < NSLOTS=64; reference uses categorical
    # codes which are very small integers. We use NSLOTS=64 as safe upper bound.
    slot = rf * 8 + ls

    qty = tl.load(qty_ptr + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)

    one_minus_disc = 1.0 - disc
    disc_price = price * one_minus_disc
    charge = disc_price * (1.0 + tax)

    # For each group slot, sum the values where slot matches and keep is true.
    for g in tl.static_range(0, NSLOTS):
        m = keep & (slot == g)
        s_qty = tl.sum(tl.where(m, qty, 0.0))
        s_base = tl.sum(tl.where(m, price, 0.0))
        s_dp = tl.sum(tl.where(m, disc_price, 0.0))
        s_ch = tl.sum(tl.where(m, charge, 0.0))
        s_disc = tl.sum(tl.where(m, disc, 0.0))
        cnt = tl.sum(tl.where(m, 1, 0).to(tl.int64))

        # Only emit atomics for groups that had any rows in this block to reduce contention.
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

_NSLOTS = 64  # rf*8 + ls; categorical codes are tiny so 64 slots is plenty.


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
    Fused single-pass Triton kernel:
      - Reads each row's columns once from HBM
      - Filters by shipdate
      - Projects disc_price / charge in registers
      - Reduces into 64 group slots (rf*8 + ls) per block
      - atomic_add to global per-group accumulators

    This replaces the multi-pass eager torch path (mask -> 6 gathers -> 6 scatter_adds)
    with one fused memory-bound kernel pass over lineitem.
    """
    device = l_extendedprice.device
    n = l_extendedprice.numel()

    sum_qty = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    sum_base = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    sum_disc_price = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    sum_charge = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    sum_disc = torch.zeros(_NSLOTS, dtype=torch.float64, device=device)
    count = torch.zeros(_NSLOTS, dtype=torch.int64, device=device)

    # Ensure inputs are contiguous int32 for codes/dates
    rf_i32 = l_returnflag_code.to(torch.int32) if l_returnflag_code.dtype != torch.int32 else l_returnflag_code
    ls_i32 = l_linestatus_code.to(torch.int32) if l_linestatus_code.dtype != torch.int32 else l_linestatus_code
    sd_i32 = l_shipdate_days.to(torch.int32) if l_shipdate_days.dtype != torch.int32 else l_shipdate_days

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

    # Find non-empty groups, build output tensors mimicking reference output
    nonempty_mask = count > 0
    nonempty_idx = torch.nonzero(nonempty_mask, as_tuple=False).squeeze(1)  # int64 slot ids

    rf_out = (nonempty_idx // 8).to(torch.int64)
    ls_out = (nonempty_idx % 8).to(torch.int64)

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

    # Reference sorts by unique_keys = rf*256 + ls (its encoding).
    # Our slot encoding rf*8 + ls preserves the same order since ls < 8 in both.
    # nonempty_idx is already sorted ascending, so rf,ls are sorted by (rf, ls).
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

    # Encode string columns l_returnflag, l_linestatus to integer codes (single-char strings).
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    # Use categorical codes for encoding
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

    # Decode category codes back to strings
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
