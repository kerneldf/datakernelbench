import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton
import triton.language as tl

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [8, 16]
        for s in [3, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr, shipdate_ptr,
    qty_ptr, price_ptr, disc_ptr, tax_ptr,
    out_ptr,
    shipdate_limit,
    n_ls,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load all columns for this block
    rf = tl.load(rf_ptr + offs, mask=mask, other=0)
    ls = tl.load(ls_ptr + offs, mask=mask, other=0)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_limit + 1)
    
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=mask, other=0.0)

    # Date filter
    date_ok = shipdate <= shipdate_limit
    valid_mask = mask & date_ok
    
    # Compute group index for each element: rf * n_ls + ls
    # TPC-H has 3 return flags (A, N, R) and 2 line statuses (F, O) = 6 groups
    group_idx = rf * n_ls + ls
    
    # Compute derived values
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)
    
    # Block-level reduction: accumulate per-group in registers
    # 6 groups, 6 aggregates each: sum_qty, sum_base, sum_disc_price, sum_charge, sum_disc, count
    # We accumulate in 6 separate arrays of size 6
    acc_qty = tl.zeros([6], dtype=tl.float64)
    acc_base = tl.zeros([6], dtype=tl.float64)
    acc_disc_price = tl.zeros([6], dtype=tl.float64)
    acc_charge = tl.zeros([6], dtype=tl.float64)
    acc_disc = tl.zeros([6], dtype=tl.float64)
    acc_count = tl.zeros([6], dtype=tl.float64)
    
    # For each group, accumulate matching rows
    for g in tl.static_range(6):
        group_match = (group_idx == g) & valid_mask
        acc_qty[g] = tl.sum(tl.where(group_match, qty, 0.0))
        acc_base[g] = tl.sum(tl.where(group_match, price, 0.0))
        acc_disc_price[g] = tl.sum(tl.where(group_match, disc_price, 0.0))
        acc_charge[g] = tl.sum(tl.where(group_match, charge, 0.0))
        acc_disc[g] = tl.sum(tl.where(group_match, disc, 0.0))
        acc_count[g] = tl.sum(group_match.to(tl.float64))
    
    # Write block's partial sums to global memory (one atomic per aggregate per group)
    # Output layout: out[group * 6 + agg] where agg in [0..5]
    for g in tl.static_range(6):
        base_idx = g * 6
        tl.atomic_add(out_ptr + base_idx + 0, acc_qty[g])
        tl.atomic_add(out_ptr + base_idx + 1, acc_base[g])
        tl.atomic_add(out_ptr + base_idx + 2, acc_disc_price[g])
        tl.atomic_add(out_ptr + base_idx + 3, acc_charge[g])
        tl.atomic_add(out_ptr + base_idx + 4, acc_disc[g])
        tl.atomic_add(out_ptr + base_idx + 5, acc_count[g])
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
    Description: TPC-H Q1 pricing summary report. Uses a fused Triton kernel with block-level 
                 register reduction to minimize global atomics. Each block accumulates per-group 
                 sums in registers (6 groups × 6 aggregates), then writes once per group to global 
                 memory. This reduces atomics from O(n_rows) to O(n_blocks × 6), significantly 
                 improving throughput on memory-bound scans.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode categorical columns to int32 codes
    rf_series = df_lineitem["l_returnflag"].astype("category")
    ls_series = df_lineitem["l_linestatus"].astype("category")
    
    rf_categories = rf_series.cat.categories.to_pandas().tolist()
    ls_categories = ls_series.cat.categories.to_pandas().tolist()
    
    n_rf = len(rf_categories)
    n_ls = len(ls_categories)
    n_groups = n_rf * n_ls  # Should be 6 for TPC-H
    
    # Tensors
    l_returnflag_code_t = torch.as_tensor(rf_series.cat.codes.astype("int32").to_cupy(), device="cuda")
    l_linestatus_code_t = torch.as_tensor(ls_series.cat.codes.astype("int32").to_cupy(), device="cuda")
    
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64, device="cuda")
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64, device="cuda")
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64, device="cuda")
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64, device="cuda")
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(), device="cuda"
    )
    
    n_elements = l_quantity_t.numel()
    
    # Output buffer: [n_groups * 6 aggregates]
    # Layout: out[group * 6 + agg] where agg in [sum_qty, sum_base, sum_disc_price, sum_charge, sum_disc, count]
    out_buffer = torch.zeros(n_groups * 6, dtype=torch.float64, device="cuda")
    
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    
    _K._q1_kernel[grid](
        l_returnflag_code_t, l_linestatus_code_t, l_shipdate_days_t,
        l_quantity_t, l_extendedprice_t, l_discount_t, l_tax_t,
        out_buffer,
        shipdate_hi_days,
        n_ls,
        n_elements,
    )
    
    # Post-processing on host
    out_tensor = out_buffer.reshape(n_groups, 6)
    out_cpu = out_tensor.cpu()
    
    results = []
    for r_idx in range(n_rf):
        for l_idx in range(n_ls):
            group_idx = r_idx * n_ls + l_idx
            count = out_cpu[group_idx, 5].item()
            if count == 0:
                continue
            
            rf_str = rf_categories[r_idx]
            ls_str = ls_categories[l_idx]
            
            sum_qty = out_cpu[group_idx, 0].item()
            sum_base = out_cpu[group_idx, 1].item()
            sum_disc_price = out_cpu[group_idx, 2].item()
            sum_charge = out_cpu[group_idx, 3].item()
            sum_disc = out_cpu[group_idx, 4].item()
            
            avg_qty = sum_qty / count
            avg_price = sum_base / count
            avg_disc = sum_disc / count
            
            results.append({
                "l_returnflag": rf_str,
                "l_linestatus": ls_str,
                "sum_qty": sum_qty,
                "sum_base_price": sum_base,
                "sum_disc_price": sum_disc_price,
                "sum_charge": sum_charge,
                "avg_qty": avg_qty,
                "avg_price": avg_price,
                "avg_disc": avg_disc,
                "count_order": int(count),
            })
    
    # Sort by l_returnflag, l_linestatus
    results.sort(key=lambda x: (x["l_returnflag"], x["l_linestatus"]))
    
    return cudf.DataFrame(results)
