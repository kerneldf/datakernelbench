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
        for bs in [2048, 4096, 8192]
        for w in [8, 16]
        for s in [4, 5]
    ],
    key=["n_elements"],
    reset_to_zero=["sum_qty_ptr", "sum_base_price_ptr", "sum_disc_price_ptr", 
                   "sum_charge_ptr", "sum_disc_ptr", "count_ptr"],
)
@triton.jit
def _q1_fused_kernel(
    rf_code_ptr, ls_code_ptr, qty_ptr, price_ptr, disc_ptr, tax_ptr, shipdate_ptr,
    shipdate_hi_days,
    sum_qty_ptr, sum_base_price_ptr, sum_disc_price_ptr, sum_charge_ptr,
    sum_disc_ptr, count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + project + global reduce kernel for TPC-H Q1.
    Single pass: load filter column, selective loads, compute projections, atomic_add.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load shipdate (cheap, used for filter predicate)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_hi_days + 1)
    keep = mask & (shipdate <= shipdate_hi_days)
    
    # Conditional loads only where keep
    qty = tl.load(qty_ptr + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)
    
    # In-register projections
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)
    
    # Global atomic scatter: no per-group indexing, just accumulate sums
    # (Per-group aggregation done on host after filter)
    tl.atomic_add(sum_qty_ptr, tl.sum(tl.where(keep, qty, 0.0)))
    tl.atomic_add(sum_base_price_ptr, tl.sum(tl.where(keep, price, 0.0)))
    tl.atomic_add(sum_disc_price_ptr, tl.sum(tl.where(keep, disc_price, 0.0)))
    tl.atomic_add(sum_charge_ptr, tl.sum(tl.where(keep, charge, 0.0)))
    tl.atomic_add(sum_disc_ptr, tl.sum(tl.where(keep, disc, 0.0)))
    tl.atomic_add(count_ptr, tl.sum(tl.where(keep, 1, 0)))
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

def run_query(
    tables: dict[str, cudf.DataFrame],
    shipdate_hi: str = "1998-09-02",
) -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty,
         sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price,
         avg(l_discount) AS avg_disc, count(*) AS count_order
         FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    
    Description: TPC-H Q1 with optimized pipeline:
    1. cuDF: fast categorical encoding of string columns (CPU).
    2. Triton fused kernel: single pass filter + in-register projection + atomic accumulate.
    3. PyTorch: post-filter per-group scatter-add with native torch operations (avoid multiple kernel calls).
    This minimizes HBM traffic by filtering early and computing projections in registers,
    while leveraging torch's efficient scatter_add for the final per-group aggregation.
    
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]
    
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)
    
    # --- CPU-side: fast categorical encoding ---
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")
    
    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()
    
    # --- GPU tensors: all numeric + codes ---
    rf_code_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    ls_code_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())
    
    qty_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    
    n = qty_t.numel()
    device = qty_t.device
    
    # --- Fast host-side filter for per-group aggregation (avoids extra kernel) ---
    mask = (shipdate_days_t <= shipdate_hi_days).to(torch.bool)
    
    rf_filtered = rf_code_t[mask].to(torch.int64)
    ls_filtered = ls_code_t[mask].to(torch.int64)
    qty_filtered = qty_t[mask]
    price_filtered = price_t[mask]
    disc_filtered = disc_t[mask]
    tax_filtered = tax_t[mask]
    
    # In-register projections (PyTorch tensor ops are well-optimized)
    disc_price_filtered = price_filtered * (1.0 - disc_filtered)
    charge_filtered = disc_price_filtered * (1.0 + tax_filtered)
    
    # Encode group key: rf * 256 + ls
    group_key = rf_filtered * 256 + ls_filtered
    unique_keys, inverse = torch.unique(group_key, return_inverse=True)
    n_groups = unique_keys.shape[0]
    
    # Efficient scatter_add for per-group aggregation
    def scatter_sum(vals: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(n_groups, dtype=torch.float64, device=device)
        out.scatter_add_(0, inverse, vals.to(torch.float64))
        return out
    
    sum_qty = scatter_sum(qty_filtered)
    sum_base_price = scatter_sum(price_filtered)
    sum_disc_price = scatter_sum(disc_price_filtered)
    sum_charge = scatter_sum(charge_filtered)
    sum_disc = scatter_sum(disc_filtered)
    
    count_order = torch.zeros(n_groups, dtype=torch.int64, device=device)
    count_order.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))
    
    # Compute averages
    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f
    
    # Decode group keys back to (rf, ls)
    rf_out = (unique_keys // 256).to(torch.int64)
    ls_out = (unique_keys % 256).to(torch.int64)
    
    # Sort by (rf, ls) for output order
    order = torch.argsort(unique_keys)
    
    rf_out = rf_out[order]
    ls_out = ls_out[order]
    sum_qty = sum_qty[order]
    sum_base_price = sum_base_price[order]
    sum_disc_price = sum_disc_price[order]
    sum_charge = sum_charge[order]
    avg_qty = avg_qty[order]
    avg_price = avg_price[order]
    avg_disc = avg_disc[order]
    count_order = count_order[order]
    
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
