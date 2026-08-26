import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton
import triton.language as tl

# Triton kernel source for fused filter + group-by aggregation
# Uses a fixed-size accumulator buffer (65536 keys) to avoid dynamic hash maps.
# Key = rf_code * 256 + ls_code. Max key = 65535.
# Accumulator layout: [key * 6 + col_idx], where cols are:
# 0: sum_qty, 1: sum_base_price, 2: sum_disc_price, 3: sum_charge, 4: sum_disc, 5: count (as float64)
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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr,
    qty_ptr, price_ptr, disc_ptr, tax_ptr, shipdate_ptr,
    shipdate_hi,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load filter column (shipdate)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_hi + 1)
    keep_mask = mask & (shipdate <= shipdate_hi)

    # Load group keys (only needed if kept)
    # We load them unconditionally for simplicity, but only use if keep_mask
    rf = tl.load(rf_ptr + offs, mask=mask, other=0).to(tl.int64)
    ls = tl.load(ls_ptr + offs, mask=mask, other=0).to(tl.int64)
    key = rf * 256 + ls

    # Load measure columns (conditional load based on keep_mask for efficiency)
    qty = tl.load(qty_ptr + offs, mask=keep_mask, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep_mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep_mask, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep_mask, other=0.0)

    # Compute aggregates in registers
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)

    # Accumulate into global buffer
    # out_ptr is flattened: [key * 6 + col]
    # Cols: 0:qty, 1:price, 2:disc_price, 3:charge, 4:disc, 5:count
    base_idx = key * 6

    tl.atomic_add(out_ptr + base_idx + 0, qty, sem="acq_rel")
    tl.atomic_add(out_ptr + base_idx + 1, price, sem="acq_rel")
    tl.atomic_add(out_ptr + base_idx + 2, disc_price, sem="acq_rel")
    tl.atomic_add(out_ptr + base_idx + 3, charge, sem="acq_rel")
    tl.atomic_add(out_ptr + base_idx + 4, disc, sem="acq_rel")
    tl.atomic_add(out_ptr + base_idx + 5, tl.where(keep_mask, 1.0, 0.0), sem="acq_rel")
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
    """
    Fused Triton kernel for TPC-H Q1 aggregation.
    Replaces reference eager masking + unique + scatter_add with a single GPU pass.
    Uses a fixed-size accumulator buffer (65536 keys) to avoid dynamic group management overhead.
    """
    n = l_quantity.numel()
    device = l_quantity.device

    # Accumulator: 65536 keys * 6 cols (5 sums + 1 count)
    # Using float64 for all, including count, for atomic simplicity.
    acc = torch.zeros(65536 * 6, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        l_returnflag_code, l_linestatus_code,
        l_quantity, l_extendedprice, l_discount, l_tax, l_shipdate_days,
        shipdate_hi_days,
        acc,
        n,
    )

    # Reshape accumulator to (65536, 6)
    acc = acc.view(65536, 6)

    # Extract valid groups (count > 0)
    counts = acc[:, 5]
    valid_mask = counts > 0.0
    valid_keys = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)

    if valid_keys.numel() == 0:
        # Return empty tensors with correct dtypes
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
        )

    # Sort by key (which implies sort by rf, ls)
    # valid_keys is already sorted from nonzero, but ensure stability
    order = torch.argsort(valid_keys)
    sorted_keys = valid_keys[order]

    # Decode keys
    rf_out = (sorted_keys // 256).to(torch.int64)
    ls_out = (sorted_keys % 256).to(torch.int64)

    # Extract aggregates
    sum_qty = acc[sorted_keys, 0]
    sum_base_price = acc[sorted_keys, 1]
    sum_disc_price = acc[sorted_keys, 2]
    sum_charge = acc[sorted_keys, 3]
    sum_disc = acc[sorted_keys, 4]
    count_order_f = acc[sorted_keys, 5]
    count_order = count_order_f.to(torch.int64)

    # Compute averages
    avg_qty = sum_qty / count_order_f
    avg_price = sum_base_price / count_order_f
    avg_disc = sum_disc / count_order_f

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
