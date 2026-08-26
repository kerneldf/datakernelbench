import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton
import triton.language as tl

# Triton kernel source must be in a separate string and loaded via tempfile
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=[
        "out_qty_ptr", "out_base_price_ptr", "out_disc_price_ptr",
        "out_charge_ptr", "out_disc_ptr", "out_count_ptr"
    ],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr,
    qty_ptr, price_ptr, disc_ptr, tax_ptr, shipdate_ptr,
    shipdate_hi,
    out_qty_ptr, out_base_price_ptr, out_disc_price_ptr,
    out_charge_ptr, out_disc_ptr, out_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load data
    rf = tl.load(rf_ptr + offs, mask=mask, other=0)
    ls = tl.load(ls_ptr + offs, mask=mask, other=0)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_hi + 1)
    
    # Filter mask
    date_ok = shipdate <= shipdate_hi
    valid = mask & date_ok

    # Load metrics
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=mask, other=0.0)

    # Precompute derived values
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)

    # TPC-H has small cardinality: rf in {A,N,R}, ls in {F,O}
    # We iterate over possible codes to accumulate into specific bins
    # Using static_range for compile-time unrolling
    
    for r_code in tl.static_range(4):
        for l_code in tl.static_range(2):
            # Check if this row belongs to this group
            group_mask = valid & (rf == r_code) & (ls == l_code)
            
            # Compute sums for this group within this block
            # tl.where requires 3 arguments: condition, x, y
            s_qty = tl.sum(tl.where(group_mask, qty, 0.0))
            s_price = tl.sum(tl.where(group_mask, price, 0.0))
            s_disc_price = tl.sum(tl.where(group_mask, disc_price, 0.0))
            s_charge = tl.sum(tl.where(group_mask, charge, 0.0))
            s_disc = tl.sum(tl.where(group_mask, disc, 0.0))
            s_count = tl.sum(tl.where(group_mask, 1.0, 0.0))

            # Compute global index: rf * 256 + ls
            gid = r_code * 256 + l_code

            # Atomic add to global memory
            tl.atomic_add(out_qty_ptr + gid, s_qty)
            tl.atomic_add(out_base_price_ptr + gid, s_price)
            tl.atomic_add(out_disc_price_ptr + gid, s_disc_price)
            tl.atomic_add(out_charge_ptr + gid, s_charge)
            tl.atomic_add(out_disc_ptr + gid, s_disc)
            tl.atomic_add(out_count_ptr + gid, s_count)
'''

def _load_kernels():
    """Loads Triton kernels from a temporary file to satisfy JIT requirements."""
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
    Description: TPC-H Q1 pricing summary report. Uses a fused Triton kernel to filter, project, 
                 and aggregate in a single GPU pass, reducing memory bandwidth pressure compared 
                 to multiple eager torch operations.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode string columns to category codes (int32)
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")

    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    
    # Preserve categories for decoding later
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

    # Transfer to GPU tensors
    l_returnflag_code_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    l_linestatus_code_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())

    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    n = l_quantity_t.numel()
    device = l_quantity_t.device
    
    # Allocate output buffers (size 1024 covers rf*256+ls for rf<4)
    out_qty = torch.zeros(1024, dtype=torch.float64, device=device)
    out_base_price = torch.zeros(1024, dtype=torch.float64, device=device)
    out_disc_price = torch.zeros(1024, dtype=torch.float64, device=device)
    out_charge = torch.zeros(1024, dtype=torch.float64, device=device)
    out_disc = torch.zeros(1024, dtype=torch.float64, device=device)
    out_count = torch.zeros(1024, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._q1_kernel[grid](
        l_returnflag_code_t, l_linestatus_code_t,
        l_quantity_t, l_extendedprice_t, l_discount_t, l_tax_t, l_shipdate_days_t,
        shipdate_hi_days,
        out_qty, out_base_price, out_disc_price,
        out_charge, out_disc, out_count,
        n,
    )
    
    # Post-process: Extract non-zero groups
    count_order = out_count.to(torch.int64)
    active_mask = count_order > 0
    active_indices = torch.nonzero(active_mask, as_tuple=True)[0]
    
    # If no rows match, return empty DataFrame
    if active_indices.numel() == 0:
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

    # Gather active data
    rf_out_codes = (active_indices // 256).to(torch.int64)
    ls_out_codes = (active_indices % 256).to(torch.int64)
    
    sum_qty = out_qty[active_indices]
    sum_base_price = out_base_price[active_indices]
    sum_disc_price = out_disc_price[active_indices]
    sum_charge = out_charge[active_indices]
    sum_disc = out_disc[active_indices]
    count_order_active = count_order[active_indices]
    
    # Compute averages
    count_f = count_order_active.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f
    
    # Decode categories
    rf_out_codes_host = rf_out_codes.cpu().tolist()
    ls_out_codes_host = ls_out_codes.cpu().tolist()
    
    rf_strs = [rf_categories[i] if i < len(rf_categories) else str(i) for i in rf_out_codes_host]
    ls_strs = [ls_categories[i] if i < len(ls_categories) else str(i) for i in ls_out_codes_host]
    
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
        "count_order": count_order_active,
    })
