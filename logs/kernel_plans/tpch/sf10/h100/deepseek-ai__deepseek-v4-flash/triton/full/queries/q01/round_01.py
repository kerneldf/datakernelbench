import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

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
    reset_to_zero=["sum_qty", "sum_base_price", "sum_disc_price", "sum_charge", "count_order", "sum_disc"],
)
@triton.jit
def _q1_fused_kernel(
    returnflag_ptr, linestatus_ptr, quantity_ptr, price_ptr, discount_ptr, tax_ptr, shipdate_ptr,
    date_hi, out_rf_ptr, out_ls_ptr, sum_qty_ptr, sum_base_price_ptr, sum_disc_price_ptr,
    sum_charge_ptr, count_order_ptr, sum_disc_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi + 1)
    keep = mask & (shipdate <= date_hi)
    
    rf = tl.load(returnflag_ptr + offs, mask=keep, other=0).to(tl.int64)
    ls = tl.load(linestatus_ptr + offs, mask=keep, other=0).to(tl.int64)
    qty = tl.load(quantity_ptr + offs, mask=keep, other=0.0)
    ep = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(discount_ptr + offs, mask=keep, other=0.0).to(tl.float64)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0).to(tl.float64)
    
    disc_price = ep * (1.0 - disc)
    charge = disc_price * (1.0 + tax)
    group_key = rf * 256 + ls
    
    for i in tl.static_range(1024):
        valid = keep & (group_key == i)
        if tl.sum(valid) > 0:
            qty_sum = tl.sum(tl.where(valid, qty, 0.0))
            bp_sum = tl.sum(tl.where(valid, ep, 0.0))
            dp_sum = tl.sum(tl.where(valid, disc_price, 0.0))
            ch_sum = tl.sum(tl.where(valid, charge, 0.0))
            disc_sum = tl.sum(tl.where(valid, disc, 0.0))
            cnt = tl.sum(valid.to(tl.int64))
            
            tl.atomic_add(sum_qty_ptr + i, qty_sum)
            tl.atomic_add(sum_base_price_ptr + i, bp_sum)
            tl.atomic_add(sum_disc_price_ptr + i, dp_sum)
            tl.atomic_add(sum_charge_ptr + i, ch_sum)
            tl.atomic_add(count_order_ptr + i, cnt)
            tl.atomic_add(sum_disc_ptr + i, disc_sum)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _encode_groups_kernel(
    rf_ptr, ls_ptr, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    rf = tl.load(rf_ptr + offs, mask=mask, other=0).to(tl.int64)
    ls = tl.load(ls_ptr + offs, mask=mask, other=0).to(tl.int64)
    out = rf * 256 + ls
    tl.store(out_ptr + offs, out, mask=mask)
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

def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    Description: TPC-H Q1 pricing summary report aggregated by return flag and line status.
    Fused Triton kernel approach: single kernel launch performs filter, projection, and atomic-add based aggregation
    for up to 1024 groups (RF*256+LS encoding). This avoids multiple cuDF round-trips and torch scatter operations,
    significantly reducing HBM traffic and launch overhead.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]

    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode string columns to integer codes
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")
    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

    rf_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy(), dtype=torch.int32)
    ls_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy(), dtype=torch.int32)
    qty_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    shipdate_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    n = rf_t.numel()
    max_groups = 1024
    
    # Initialize output accumulators
    sum_qty_out = torch.zeros(max_groups, dtype=torch.float64, device=rf_t.device)
    sum_base_price_out = torch.zeros(max_groups, dtype=torch.float64, device=rf_t.device)
    sum_disc_price_out = torch.zeros(max_groups, dtype=torch.float64, device=rf_t.device)
    sum_charge_out = torch.zeros(max_groups, dtype=torch.float64, device=rf_t.device)
    count_order_out = torch.zeros(max_groups, dtype=torch.int64, device=rf_t.device)
    sum_disc_out = torch.zeros(max_groups, dtype=torch.float64, device=rf_t.device)
    
    # Keep track of which groups were seen and their rf/ls values
    group_rf = torch.empty(max_groups, dtype=torch.int64, device=rf_t.device)
    group_ls = torch.empty(max_groups, dtype=torch.int64, device=rf_t.device)

    # Launch fused kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_fused_kernel[grid](
        rf_t, ls_t, qty_t, price_t, disc_t, tax_t, shipdate_t,
        shipdate_hi_days,
        group_rf, group_ls,
        sum_qty_out, sum_base_price_out, sum_disc_price_out, sum_charge_out,
        count_order_out, sum_disc_out,
        n,
    )

    # Find non-zero groups and build results
    mask_nonzero = count_order_out > 0
    nonzero_indices = torch.where(mask_nonzero)[0]
    n_groups = nonzero_indices.numel()
    
    # Extract group keys from the unique values
    # We need the actual rf and ls codes for the groups
    # Reconstruct from the group index modulo 256
    # First, find which groups are active by scanning
    rf_out_list = []
    ls_out_list = []
    sum_qty_list = []
    sum_base_price_list = []
    sum_disc_price_list = []
    sum_charge_list = []
    count_order_list = []
    sum_disc_list = []
    
    for idx in nonzero_indices.tolist():
        i = idx
        # Extract rf and ls from group_key = rf*256 + ls, but rf and ls are codes
        # We need the categorical codes, not the original values
        rf_out_list.append(i // 256)
        ls_out_list.append(i % 256)
        sum_qty_list.append(sum_qty_out[i].item())
        sum_base_price_list.append(sum_base_price_out[i].item())
        sum_disc_price_list.append(sum_disc_price_out[i].item())
        sum_charge_list.append(sum_charge_out[i].item())
        sum_disc_list.append(sum_disc_out[i].item())
        count_order_list.append(count_order_out[i].item())

    if n_groups == 0:
        return cudf.DataFrame({
            "l_returnflag": cudf.Series([], dtype="object"),
            "l_linestatus": cudf.Series([], dtype="object"),
            "sum_qty": cudf.Series([], dtype="float64"),
            "sum_base_price": cudf.Series([], dtype="float64"),
            "sum_disc_price": cudf.Series([], dtype="float64"),
            "sum_charge": cudf.Series([], dtype="float64"),
            "avg_qty": cudf.Series([], dtype="float64"),
            "avg_price": cudf.Series([], dtype="float64"),
            "avg_disc": cudf.Series([], dtype="float64"),
            "count_order": cudf.Series([], dtype="int64"),
        })

    # Convert to tensors
    rf_out_t = torch.tensor(rf_out_list, dtype=torch.int64)
    ls_out_t = torch.tensor(ls_out_list, dtype=torch.int64)
    sum_qty_t = torch.tensor(sum_qty_list, dtype=torch.float64)
    sum_base_price_t = torch.tensor(sum_base_price_list, dtype=torch.float64)
    sum_disc_price_t = torch.tensor(sum_disc_price_list, dtype=torch.float64)
    sum_charge_t = torch.tensor(sum_charge_list, dtype=torch.float64)
    count_order_t = torch.tensor(count_order_list, dtype=torch.int64)
    sum_disc_t = torch.tensor(sum_disc_list, dtype=torch.float64)

    # Sort by (rf, ls)
    sort_keys = rf_out_t * 256 + ls_out_t
    order = torch.argsort(sort_keys)
    
    rf_out_sorted = rf_out_t[order]
    ls_out_sorted = ls_out_t[order]
    sum_qty_sorted = sum_qty_t[order]
    sum_base_price_sorted = sum_base_price_t[order]
    sum_disc_price_sorted = sum_disc_price_t[order]
    sum_charge_sorted = sum_charge_t[order]
    count_order_sorted = count_order_t[order]
    sum_disc_sorted = sum_disc_t[order]

    # Compute averages
    count_f = count_order_sorted.to(torch.float64)
    avg_qty = sum_qty_sorted / count_f
    avg_price = sum_base_price_sorted / count_f
    avg_disc = sum_disc_sorted / count_f

    # Decode category codes back to strings
    rf_out_host = rf_out_sorted.cpu().tolist()
    ls_out_host = ls_out_sorted.cpu().tolist()
    rf_strs = [rf_categories[i] if i < len(rf_categories) else "" for i in rf_out_host]
    ls_strs = [ls_categories[i] if i < len(ls_categories) else "" for i in ls_out_host]

    return cudf.DataFrame({
        "l_returnflag": cudf.Series(rf_strs),
        "l_linestatus": cudf.Series(ls_strs),
        "sum_qty": sum_qty_sorted,
        "sum_base_price": sum_base_price_sorted,
        "sum_disc_price": sum_disc_price_sorted,
        "sum_charge": sum_charge_sorted,
        "avg_qty": avg_qty,
        "avg_price": avg_price,
        "avg_disc": avg_disc,
        "count_order": count_order_sorted,
    })
