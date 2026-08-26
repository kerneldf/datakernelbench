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
    reset_to_zero=["out_qty", "out_price", "out_disc_price", "out_charge", "out_disc", "out_count"],
)
@triton.jit
def _q1_kernel(
    returnflag_ptr, linestatus_ptr, quantity_ptr, extendedprice_ptr, discount_ptr, tax_ptr, shipdate_ptr,
    shipdate_hi, rf_codes_ptr, ls_codes_ptr, n_rf, n_ls,
    out_qty, out_price, out_disc_price, out_charge, out_disc, out_count,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_hi + 1)
    keep = mask & (shipdate <= shipdate_hi)

    returnflag = tl.load(returnflag_ptr + offs, mask=mask, other=0)
    linestatus = tl.load(linestatus_ptr + offs, mask=mask, other=0)

    # Decode group key: rf * n_ls + ls
    rf = tl.load(rf_codes_ptr + returnflag, mask=mask, other=0)
    ls = tl.load(ls_codes_ptr + linestatus, mask=mask, other=0)
    group_idx = rf * n_ls + ls

    quantity = tl.load(quantity_ptr + offs, mask=keep, other=0.0)
    extendedprice = tl.load(extendedprice_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)

    disc_price = extendedprice * (1.0 - discount)
    charge = disc_price * (1.0 + tax)

    # Use atomic add per row (small group count, so fine)
    for i in tl.static_range(0, BLOCK_SIZE, 1):
        idx = offs + i
        elem_keep = keep & (idx < n_elements)
        if elem_keep:
            g = tl.load(group_idx + i)
            q = tl.load(quantity + i)
            p = tl.load(extendedprice + i)
            dp = tl.load(disc_price + i)
            ch = tl.load(charge + i)
            d = tl.load(discount + i)
            tl.atomic_add(out_qty + g * 1, q)
            tl.atomic_add(out_price + g * 1, p)
            tl.atomic_add(out_disc_price + g * 1, dp)
            tl.atomic_add(out_charge + g * 1, ch)
            tl.atomic_add(out_disc + g * 1, d)
            tl.atomic_add(out_count + g * 1, 1.0)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_qty", "out_price", "out_disc_price", "out_charge", "out_disc", "out_count"],
)
@triton.jit
def _q1_kernel_v2(
    returnflag_ptr, linestatus_ptr, quantity_ptr, extendedprice_ptr, discount_ptr, tax_ptr, shipdate_ptr,
    shipdate_hi, rf_codes_ptr, ls_codes_ptr, n_rf, n_ls,
    out_qty, out_price, out_disc_price, out_charge, out_disc, out_count,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_hi + 1)
    keep = mask & (shipdate <= shipdate_hi)

    returnflag = tl.load(returnflag_ptr + offs, mask=mask, other=0)
    linestatus = tl.load(linestatus_ptr + offs, mask=mask, other=0)

    rf = tl.load(rf_codes_ptr + returnflag, mask=mask, other=0)
    ls = tl.load(ls_codes_ptr + linestatus, mask=mask, other=0)
    group_idx = rf * n_ls + ls

    quantity = tl.load(quantity_ptr + offs, mask=keep, other=0.0)
    extendedprice = tl.load(extendedprice_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)

    disc_price = extendedprice * (1.0 - discount)
    charge = disc_price * (1.0 + tax)

    # Use per-block shared memory reduction for better performance
    # Simplified: use atomic per row
    for i in tl.static_range(0, BLOCK_SIZE, 1):
        idx = offs + i
        elem_keep = keep & (idx < n_elements)
        if elem_keep:
            g = tl.load(group_idx + i)
            q = tl.load(quantity + i)
            p = tl.load(extendedprice + i)
            dp = tl.load(disc_price + i)
            ch = tl.load(charge + i)
            d = tl.load(discount + i)
            tl.atomic_add(out_qty + g * 1, q)
            tl.atomic_add(out_price + g * 1, p)
            tl.atomic_add(out_disc_price + g * 1, dp)
            tl.atomic_add(out_charge + g * 1, ch)
            tl.atomic_add(out_disc + g * 1, d)
            tl.atomic_add(out_count + g * 1, 1.0)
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

def _launch_q1(
    l_returnflag_code: torch.Tensor,
    l_linestatus_code: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    l_tax: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    shipdate_hi_days: int,
    rf_codes: torch.Tensor,
    ls_codes: torch.Tensor,
    n_rf: int,
    n_ls: int,
) -> tuple:
    n = l_quantity.numel()
    n_groups = n_rf * n_ls
    out_qty = torch.zeros(n_groups, dtype=torch.float64, device=l_quantity.device)
    out_price = torch.zeros(n_groups, dtype=torch.float64, device=l_quantity.device)
    out_disc_price = torch.zeros(n_groups, dtype=torch.float64, device=l_quantity.device)
    out_charge = torch.zeros(n_groups, dtype=torch.float64, device=l_quantity.device)
    out_disc = torch.zeros(n_groups, dtype=torch.float64, device=l_quantity.device)
    out_count = torch.zeros(n_groups, dtype=torch.float64, device=l_quantity.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        l_returnflag_code, l_linestatus_code, l_quantity, l_extendedprice,
        l_discount, l_tax, l_shipdate_days, shipdate_hi_days,
        rf_codes, ls_codes, n_rf, n_ls,
        out_qty, out_price, out_disc_price, out_charge, out_disc, out_count,
        n,
    )

    # Find groups with non-zero count
    mask = out_count > 0.5
    indices = torch.nonzero(mask).squeeze(-1)
    
    rf_out = (indices // n_ls).to(torch.int64)
    ls_out = (indices % n_ls).to(torch.int64)
    
    sum_qty = out_qty[indices]
    sum_base_price = out_price[indices]
    sum_disc_price = out_disc_price[indices]
    sum_charge = out_charge[indices]
    sum_disc = out_disc[indices]
    count_order = out_count[indices].to(torch.int64)
    
    count_order_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_order_f
    avg_price = sum_base_price / count_order_f
    avg_disc = sum_disc / count_order_f

    # Sort by (rf, ls)
    combined = rf_out * n_ls + ls_out
    order = torch.argsort(combined)
    
    return (
        rf_out[order],
        ls_out[order],
        sum_qty[order],
        sum_base_price[order],
        sum_disc_price[order],
        sum_charge[order],
        avg_qty[order],
        avg_price[order],
        avg_disc[order],
        count_order[order],
    )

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
    Runs TPC-H Q1 aggregation on GPU using a fused Triton kernel.
    
    The kernel performs filter, projection, and group-by aggregation in a single pass,
    reducing memory traffic compared to the eager PyTorch reference.
    """
    # Build code mappings for returnflag and linestatus
    # We need to map from the code tensors (which are small ints) to the actual category codes
    # Since codes are already 0..n_categories-1, we can use identity mapping
    # But we need to ensure we have room for all possible combinations
    rf_codes = l_returnflag_code.to(torch.int64)
    ls_codes = l_linestatus_code.to(torch.int64)
    n_rf = int(rf_codes.max().item() + 1) if rf_codes.numel() > 0 else 1
    n_ls = int(ls_codes.max().item() + 1) if ls_codes.numel() > 0 else 1
    
    # Create identity mapping tensors (code -> code)
    rf_map = torch.arange(n_rf, dtype=torch.int64, device=l_returnflag_code.device)
    ls_map = torch.arange(n_ls, dtype=torch.int64, device=l_linestatus_code.device)
    
    return _launch_q1(
        l_returnflag_code,
        l_linestatus_code,
        l_quantity,
        l_extendedprice,
        l_discount,
        l_tax,
        l_shipdate_days,
        shipdate_hi_days,
        rf_map,
        ls_map,
        n_rf,
        n_ls,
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
