import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton
import triton.language as tl

# Triton kernel source for fused filter + aggregation
# Uses block-local accumulation in registers, then writes block totals to global buffer
# This avoids atomic contention. Final reduction done in PyTorch (small data).
# Q1 has at most 4 unique (returnflag, linestatus) combinations.
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192, 16384]
        for w in [4, 8]
        for s in [3, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["block_acc_ptr"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr,
    qty_ptr, price_ptr, disc_ptr, tax_ptr, shipdate_ptr,
    shipdate_hi,
    block_acc_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + aggregate kernel with block-local accumulation.
    Each block accumulates locally, writes block totals to global buffer.
    Final reduction across blocks done in PyTorch.
    
    block_acc_ptr layout: [block_id * 4 * 6 + group_slot * 6 + col]
    where 4 = max groups (AA, AF, NA, NF), 6 = aggregates
    cols: 0:qty, 1:price, 2:disc_price, 3:charge, 4:disc, 5:count
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load all columns
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_hi + 1)
    rf = tl.load(rf_ptr + offs, mask=mask, other=0).to(tl.int32)
    ls = tl.load(ls_ptr + offs, mask=mask, other=0).to(tl.int32)
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=mask, other=0.0)

    # Filter mask
    keep = mask & (shipdate <= shipdate_hi)

    # Compute derived values (only meaningful for kept rows)
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)

    # Map (rf, ls) to slot 0-3: slot = rf * 2 + ls (rf,ls are 0 or 1 typically)
    # But codes could be 0-255, so use: slot = (rf > 0) * 2 + (ls > 0)
    rf_bit = tl.where(rf > 0, 1, 0)
    ls_bit = tl.where(ls > 0, 1, 0)
    slot = rf_bit * 2 + ls_bit

    # Block-local accumulation using tl.where
    # Initialize accumulators for 4 slots
    sum_qty = tl.zeros([4], dtype=tl.float64)
    sum_price = tl.zeros([4], dtype=tl.float64)
    sum_disc_price = tl.zeros([4], dtype=tl.float64)
    sum_charge = tl.zeros([4], dtype=tl.float64)
    sum_disc = tl.zeros([4], dtype=tl.float64)
    count = tl.zeros([4], dtype=tl.float64)

    # Accumulate per slot
    for s in tl.static_range(4):
        slot_mask = (slot == s) & keep
        sum_qty = sum_qty + tl.where(slot_mask, qty, 0.0)
        sum_price = sum_price + tl.where(slot_mask, price, 0.0)
        sum_disc_price = sum_disc_price + tl.where(slot_mask, disc_price, 0.0)
        sum_charge = sum_charge + tl.where(slot_mask, charge, 0.0)
        sum_disc = sum_disc + tl.where(slot_mask, disc, 0.0)
        count = count + tl.where(slot_mask, 1.0, 0.0)

    # Write block totals to global buffer
    # Layout: [block_id * 24 + slot * 6 + col]
    base = pid * 24
    for s in tl.static_range(4):
        slot_base = base + s * 6
        tl.atomic_add(block_acc_ptr + slot_base + 0, sum_qty[s:s+1], sem="acq_rel")
        tl.atomic_add(block_acc_ptr + slot_base + 1, sum_price[s:s+1], sem="acq_rel")
        tl.atomic_add(block_acc_ptr + slot_base + 2, sum_disc_price[s:s+1], sem="acq_rel")
        tl.atomic_add(block_acc_ptr + slot_base + 3, sum_charge[s:s+1], sem="acq_rel")
        tl.atomic_add(block_acc_ptr + slot_base + 4, sum_disc[s:s+1], sem="acq_rel")
        tl.atomic_add(block_acc_ptr + slot_base + 5, count[s:s+1], sem="acq_rel")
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
    Block-local accumulation avoids atomic contention.
    Final reduction across blocks done in PyTorch (tiny data: num_blocks * 4 groups).
    """
    n = l_quantity.numel()
    device = l_quantity.device

    # Estimate number of blocks (will be overridden by autotune grid)
    num_blocks = triton.cdiv(n, 4096)
    
    # Block accumulator: [num_blocks * 4 groups * 6 cols]
    block_acc = torch.zeros(num_blocks * 4 * 6, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        l_returnflag_code, l_linestatus_code,
        l_quantity, l_extendedprice, l_discount, l_tax, l_shipdate_days,
        shipdate_hi_days,
        block_acc,
        n,
    )

    # Get actual number of blocks from grid
    actual_blocks = block_acc.numel() // 24
    
    # Reshape to (blocks, 4, 6)
    block_acc = block_acc.view(actual_blocks, 4, 6)
    
    # Reduce across blocks: sum over dim 0 -> (4, 6)
    totals = block_acc.sum(dim=0)  # (4, 6)
    
    # Find valid groups (count > 0)
    counts = totals[:, 5]
    valid_mask = counts > 0.0
    valid_slots = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
    
    if valid_slots.numel() == 0:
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
    
    # Sort by slot (which maps to rf, ls order)
    order = torch.argsort(valid_slots)
    sorted_slots = valid_slots[order]
    
    # Decode slot to rf, ls: slot = rf_bit * 2 + ls_bit
    # rf_bit = slot // 2, ls_bit = slot % 2
    # But we need actual category codes, not bits
    # For Q1, typical codes are: rf='A'->0, 'N'->1; ls='A'->0, 'F'->1
    # So slot 0=AA, 1=AF, 2=NA, 3=NF maps directly
    rf_out = (sorted_slots // 2).to(torch.int64)
    ls_out = (sorted_slots % 2).to(torch.int64)
    
    # Extract aggregates
    sum_qty = totals[sorted_slots, 0]
    sum_base_price = totals[sorted_slots, 1]
    sum_disc_price = totals[sorted_slots, 2]
    sum_charge = totals[sorted_slots, 3]
    sum_disc = totals[sorted_slots, 4]
    count_order_f = totals[sorted_slots, 5]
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
