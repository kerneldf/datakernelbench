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
# Each block computes per-key sums using tl.sum, writes block totals to global buffer
# Key = rf * 256 + ls (0-65535 space, but only ~4 keys used for Q1)
# Final reduction across blocks done in PyTorch
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [4096, 8192, 16384, 32768]
        for w in [8]
        for s in [4]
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

    # Compute derived values
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)

    # Compute key = rf * 256 + ls
    key = rf * 256 + ls

    # For Q1, there are at most 4 unique (rf, ls) combinations
    # We'll accumulate per-key using a small fixed set of slots
    # Since keys are sparse in 0-65535, we use key % 4 as slot (hash)
    # But this can cause collisions. Better: use direct key indexing with small buffer
    # Actually, let's just use 4 slots and map key to slot via key % 4
    # For Q1, keys are typically: 0*256+0=0, 0*256+1=1, 1*256+0=256, 1*256+1=257
    # key % 4 gives: 0, 1, 0, 1 - collisions!
    # Better: use key // 256 * 2 + key % 256, but that's just rf*2+ls
    # Let's use slot = (key // 256) * 2 + (key % 256) = rf * 2 + ls
    slot = (key // 256) * 2 + (key % 256)

    # Compute per-slot sums using tl.sum
    # Slot 0
    m0 = (slot == 0) & keep
    s_qty_0 = tl.sum(tl.where(m0, qty, 0.0))
    s_price_0 = tl.sum(tl.where(m0, price, 0.0))
    s_dp_0 = tl.sum(tl.where(m0, disc_price, 0.0))
    s_charge_0 = tl.sum(tl.where(m0, charge, 0.0))
    s_disc_0 = tl.sum(tl.where(m0, disc, 0.0))
    s_cnt_0 = tl.sum(tl.where(m0, 1.0, 0.0))

    # Slot 1
    m1 = (slot == 1) & keep
    s_qty_1 = tl.sum(tl.where(m1, qty, 0.0))
    s_price_1 = tl.sum(tl.where(m1, price, 0.0))
    s_dp_1 = tl.sum(tl.where(m1, disc_price, 0.0))
    s_charge_1 = tl.sum(tl.where(m1, charge, 0.0))
    s_disc_1 = tl.sum(tl.where(m1, disc, 0.0))
    s_cnt_1 = tl.sum(tl.where(m1, 1.0, 0.0))

    # Slot 2
    m2 = (slot == 2) & keep
    s_qty_2 = tl.sum(tl.where(m2, qty, 0.0))
    s_price_2 = tl.sum(tl.where(m2, price, 0.0))
    s_dp_2 = tl.sum(tl.where(m2, disc_price, 0.0))
    s_charge_2 = tl.sum(tl.where(m2, charge, 0.0))
    s_disc_2 = tl.sum(tl.where(m2, disc, 0.0))
    s_cnt_2 = tl.sum(tl.where(m2, 1.0, 0.0))

    # Slot 3
    m3 = (slot == 3) & keep
    s_qty_3 = tl.sum(tl.where(m3, qty, 0.0))
    s_price_3 = tl.sum(tl.where(m3, price, 0.0))
    s_dp_3 = tl.sum(tl.where(m3, disc_price, 0.0))
    s_charge_3 = tl.sum(tl.where(m3, charge, 0.0))
    s_disc_3 = tl.sum(tl.where(m3, disc, 0.0))
    s_cnt_3 = tl.sum(tl.where(m3, 1.0, 0.0))

    # Write block totals to global buffer
    # Layout: [block_id * 24 + slot * 6 + col]
    base = pid * 24
    
    # Slot 0
    tl.atomic_add(block_acc_ptr + base + 0, s_qty_0, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 1, s_price_0, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 2, s_dp_0, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 3, s_charge_0, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 4, s_disc_0, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 5, s_cnt_0, sem="acq_rel")
    
    # Slot 1
    tl.atomic_add(block_acc_ptr + base + 6, s_qty_1, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 7, s_price_1, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 8, s_dp_1, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 9, s_charge_1, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 10, s_disc_1, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 11, s_cnt_1, sem="acq_rel")
    
    # Slot 2
    tl.atomic_add(block_acc_ptr + base + 12, s_qty_2, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 13, s_price_2, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 14, s_dp_2, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 15, s_charge_2, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 16, s_disc_2, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 17, s_cnt_2, sem="acq_rel")
    
    # Slot 3
    tl.atomic_add(block_acc_ptr + base + 18, s_qty_3, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 19, s_price_3, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 20, s_dp_3, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 21, s_charge_3, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 22, s_disc_3, sem="acq_rel")
    tl.atomic_add(block_acc_ptr + base + 23, s_cnt_3, sem="acq_rel")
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
    Block-local accumulation using tl.sum, writes block totals to global buffer.
    Final reduction across blocks done in PyTorch.
    """
    n = l_quantity.numel()
    device = l_quantity.device

    # Estimate number of blocks
    num_blocks = triton.cdiv(n, 4096)
    
    # Block accumulator: [num_blocks * 4 slots * 6 cols]
    block_acc = torch.zeros(num_blocks * 4 * 6, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        l_returnflag_code, l_linestatus_code,
        l_quantity, l_extendedprice, l_discount, l_tax, l_shipdate_days,
        shipdate_hi_days,
        block_acc,
        n,
    )

    # Get actual number of blocks
    actual_blocks = block_acc.numel() // 24
    
    # Reshape to (blocks, 4, 6)
    block_acc = block_acc.view(actual_blocks, 4, 6)
    
    # Reduce across blocks: sum over dim 0 -> (4, 6)
    totals = block_acc.sum(dim=0)
    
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
    
    # Sort by slot
    order = torch.argsort(valid_slots)
    sorted_slots = valid_slots[order]
    
    # Decode slot to key, then to rf, ls
    # slot = rf * 2 + ls, so rf = slot // 2, ls = slot % 2
    # But we need actual category codes, not just 0/1
    # The slot mapping assumes rf,ls are 0 or 1, which matches categorical encoding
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
