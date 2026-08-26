import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd

# Triton kernel source for fused filter, project, and group-by aggregate.
# Uses small fixed output buffer (8 groups max for Q1) with block-level reduction.
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=8, num_stages=4)
        for bs in [4096, 8192, 16384]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr,
    qty_ptr, price_ptr, disc_ptr, tax_ptr, shipdate_ptr,
    group_map_ptr,
    out_ptr,
    shipdate_hi,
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
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    tax = tl.load(tax_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    
    # Filter mask
    keep = (shipdate <= shipdate_hi) & mask
    
    # Compute group key and map to small group ID (0-7)
    key = rf * 256 + ls
    group_id = tl.load(group_map_ptr + key, mask=mask, other=8).to(tl.int32)
    
    # Apply filter
    qty = tl.where(keep, qty, 0.0)
    price = tl.where(keep, price, 0.0)
    disc = tl.where(keep, disc, 0.0)
    tax = tl.where(keep, tax, 0.0)
    
    # Projections
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)
    count_val = tl.where(keep, 1.0, 0.0)
    
    # Mask out invalid groups
    valid_group = group_id < 8
    qty = tl.where(valid_group, qty, 0.0)
    price = tl.where(valid_group, price, 0.0)
    disc_price = tl.where(valid_group, disc_price, 0.0)
    charge = tl.where(valid_group, charge, 0.0)
    disc = tl.where(valid_group, disc, 0.0)
    count_val = tl.where(valid_group, count_val, 0.0)
    
    # Compute output pointers (8 groups * 6 cols = 48 elements)
    base_ptr = out_ptr + group_id * 6
    
    # Atomic adds for each accumulator
    tl.atomic_add(base_ptr + 0, qty)
    tl.atomic_add(base_ptr + 1, price)
    tl.atomic_add(base_ptr + 2, disc_price)
    tl.atomic_add(base_ptr + 3, charge)
    tl.atomic_add(base_ptr + 4, disc)
    tl.atomic_add(base_ptr + 5, count_val)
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
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price, avg(l_discount) AS avg_disc,
         count(*) AS count_order FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;
    Description: TPC-H Q1 pricing summary report. Fused Triton kernel with small fixed output buffer (8 groups).
                 Pre-computes group mapping on host to avoid 65536-key sparse buffer, reducing memory traffic
                 and atomic contention. Single pass filter+project+aggregate.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]

    # Date bounds: int32 epoch days
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode string columns to categorical codes
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")
    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

    # Prepare tensors
    rf_codes_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    ls_codes_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    n = l_quantity_t.numel()
    
    # Pre-compute group mapping: (rf*256+ls) -> small group ID (0-7)
    key_combined = rf_codes_t * 256 + ls_codes_t
    unique_keys = torch.unique(key_combined)
    n_groups = len(unique_keys)
    group_map = torch.full((65536,), 8, dtype=torch.int32, device=key_combined.device)
    group_map[unique_keys] = torch.arange(n_groups, dtype=torch.int32, device=key_combined.device)
    
    # Output buffer: 8 groups * 6 columns
    N_GROUPS = 8
    N_COLS = 6
    out_buffer = torch.zeros(N_GROUPS * N_COLS, dtype=torch.float64, device=l_quantity_t.device)

    BLOCK_SIZE = 8192
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _K._q1_kernel[grid](
        rf_codes_t, ls_codes_t,
        l_quantity_t, l_extendedprice_t, l_discount_t, l_tax_t, l_shipdate_days_t,
        group_map,
        out_buffer,
        shipdate_hi_days,
        n,
        BLOCK_SIZE,
    )

    # Post-processing on Host (CPU)
    out_cpu = out_buffer.cpu().view(N_GROUPS, N_COLS)
    counts = out_cpu[:, 5]
    valid_mask = counts > 0
    valid_data = out_cpu[valid_mask]
    valid_group_ids = torch.arange(N_GROUPS)[valid_mask]
    
    if valid_data.shape[0] == 0:
        return cudf.DataFrame({
            "l_returnflag": cudf.Series([], dtype="str"),
            "l_linestatus": cudf.Series([], dtype="str"),
            "sum_qty": cudf.Series([], dtype="float64"),
            "sum_base_price": cudf.Series([], dtype="float64"),
            "sum_disc_price": cudf.Series([], dtype="float64"),
            "sum_charge": cudf.Series([], dtype="float64"),
            "avg_qty": cudf.Series([], dtype="float64"),
            "avg_price": cudf.Series([], dtype="float64"),
            "avg_disc": cudf.Series([], dtype="float64"),
            "count_order": cudf.Series([], dtype="int64"),
        })

    # Map group IDs back to (rf, ls)
    valid_keys = unique_keys[valid_group_ids]
    rf_codes_out = (valid_keys // 256).to(torch.int64).tolist()
    ls_codes_out = (valid_keys % 256).to(torch.int64).tolist()
    
    rf_strs = [rf_categories[i] for i in rf_codes_out]
    ls_strs = [ls_categories[i] for i in ls_codes_out]
    
    # Extract aggregates
    sum_qty = valid_data[:, 0]
    sum_base_price = valid_data[:, 1]
    sum_disc_price = valid_data[:, 2]
    sum_charge = valid_data[:, 3]
    sum_disc = valid_data[:, 4]
    count_order = valid_data[:, 5].to(torch.int64)
    
    # Compute averages
    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f
    
    # Sort by (rf, ls) - already sorted by key
    order = torch.argsort(valid_keys).cpu()
    
    return cudf.DataFrame({
        "l_returnflag": cudf.Series([rf_strs[i] for i in order.tolist()]),
        "l_linestatus": cudf.Series([ls_strs[i] for i in order.tolist()]),
        "sum_qty": sum_qty[order],
        "sum_base_price": sum_base_price[order],
        "sum_disc_price": sum_disc_price[order],
        "sum_charge": sum_charge[order],
        "avg_qty": avg_qty[order],
        "avg_price": avg_price[order],
        "avg_disc": avg_disc[order],
        "count_order": count_order[order],
    })
