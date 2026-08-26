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
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr, shipdate_ptr,
    qty_ptr, price_ptr, disc_ptr, tax_ptr,
    out_ptr,
    shipdate_limit: tl.constexpr,
    n_ls: tl.constexpr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load columns
    rf = tl.load(rf_ptr + offs, mask=mask, other=0)
    ls = tl.load(ls_ptr + offs, mask=mask, other=0)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_limit + 1)
    
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=mask, other=0.0)

    # Filter by date
    date_ok = shipdate <= shipdate_limit
    
    # Compute group index: rf * n_ls + ls
    # Each group has 6 aggregates: sum_qty, sum_base, sum_disc_price, sum_charge, sum_disc, count
    group_idx = rf * n_ls + ls
    base_idx = group_idx * 6
    
    # Mask for valid rows (date filter + bounds check)
    valid_mask = mask & date_ok
    
    # Load values only for valid rows (conditional load)
    qty_val = tl.where(valid_mask, qty, 0.0)
    price_val = tl.where(valid_mask, price, 0.0)
    disc_val = tl.where(valid_mask, disc, 0.0)
    tax_val = tl.where(valid_mask, tax, 0.0)
    
    # Compute derived values
    disc_price = price_val * (1.0 - disc_val)
    charge = disc_price * (1.0 + tax_val)
    
    # Per-thread sums (within block)
    sum_qty = tl.sum(qty_val)
    sum_base = tl.sum(price_val)
    sum_disc_price = tl.sum(disc_price)
    sum_charge = tl.sum(charge)
    sum_disc = tl.sum(disc_val)
    count = tl.sum(valid_mask.to(tl.int64))
    
    # Atomic add to global output buffer
    # Each group's aggregates are at: base_idx + [0,1,2,3,4,5]
    tl.atomic_add(out_ptr + base_idx + 0, sum_qty)
    tl.atomic_add(out_ptr + base_idx + 1, sum_base)
    tl.atomic_add(out_ptr + base_idx + 2, sum_disc_price)
    tl.atomic_add(out_ptr + base_idx + 3, sum_charge)
    tl.atomic_add(out_ptr + base_idx + 4, sum_disc)
    tl.atomic_add(out_ptr + base_idx + 5, count.to(tl.float64))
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
    Description: TPC-H Q1 pricing summary report. Uses a single fused Triton kernel to filter, project, 
                 and aggregate by group (returnflag, linestatus) in one pass over HBM. Each thread block
                 computes partial sums per group and atomically accumulates to a global output buffer.
                 Host handles category encoding/decoding and final sort.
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
    n_groups = n_rf * n_ls
    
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
    # Aggregates per group: sum_qty, sum_base, sum_disc_price, sum_charge, sum_disc, count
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
    
    # Sort by l_returnflag, l_linestatus to match reference ORDER BY
    results.sort(key=lambda x: (x["l_returnflag"], x["l_linestatus"]))
    
    return cudf.DataFrame(results)
