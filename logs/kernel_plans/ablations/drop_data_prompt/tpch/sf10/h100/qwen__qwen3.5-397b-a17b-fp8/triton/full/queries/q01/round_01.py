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
# Uses a global output buffer indexed by encoded group key (rf * 256 + ls).
# Accumulates 6 values per group: sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count.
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
    rf_ptr, ls_ptr,
    qty_ptr, price_ptr, disc_ptr, tax_ptr, shipdate_ptr,
    out_ptr,
    shipdate_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load filter column first to allow early exit optimization if needed (though we load all for simplicity)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=0)
    keep = (shipdate <= shipdate_hi) & mask
    
    # If no rows kept in this block, skip loads
    # Note: tl.reduce on keep to check if any True is expensive, so we proceed with masked loads
    
    # Load group keys
    rf = tl.load(rf_ptr + offs, mask=mask, other=0).to(tl.int32)
    ls = tl.load(ls_ptr + offs, mask=mask, other=0).to(tl.int32)
    key = rf * 256 + ls
    
    # Load numeric columns
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    tax = tl.load(tax_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    
    # Projections
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)
    count_val = tl.full_like(qty, 1.0, dtype=tl.float64)
    
    # Stack values for atomic_add: [sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count]
    # Shape: [BLOCK_SIZE, 6]
    vals = tl.stack([qty, price, disc_price, charge, disc, count_val], axis=1)
    
    # Compute pointers: out_ptr is flattened [N_KEYS * 6]
    # ptrs = out_ptr + key * 6 + col_idx
    # key: [BLOCK_SIZE], col_idx: [6] -> ptrs: [BLOCK_SIZE, 6]
    col_idx = tl.arange(0, 6)
    ptrs = out_ptr + key[:, None] * 6 + col_idx[None, :]
    
    # Atomic add with mask
    # keep: [BLOCK_SIZE] -> mask: [BLOCK_SIZE, 6]
    keep_mask = keep[:, None]
    tl.atomic_add(ptrs, vals, mask=keep_mask)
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
    Description: TPC-H Q1 pricing summary report. Uses a single fused Triton kernel to filter, project, 
                 and aggregate into a fixed-size global buffer (keyed by encoded group), reducing HBM passes 
                 compared to multi-step Torch/cuDF operations. Post-processing on host extracts valid groups.
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]

    # Date bounds: int32 epoch days
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode string columns to categorical codes (matches reference logic)
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")
    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()

    # Prepare tensors
    l_returnflag_code_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    l_linestatus_code_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())
    l_quantity_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    l_extendedprice_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    l_tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    # Date conversion: datetime64[s] -> int64 (seconds) -> days
    l_shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    n = l_quantity_t.numel()
    
    # Output buffer: 65536 keys * 6 columns (sum_qty, sum_base_price, sum_disc_price, sum_charge, sum_disc, count)
    # Max key = 255 * 256 + 255 = 65535.
    N_KEYS = 65536
    N_COLS = 6
    out_buffer = torch.zeros(N_KEYS * N_COLS, dtype=torch.float64, device=l_quantity_t.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        l_returnflag_code_t, l_linestatus_code_t,
        l_quantity_t, l_extendedprice_t, l_discount_t, l_tax_t, l_shipdate_days_t,
        out_buffer,
        shipdate_hi_days,
        n,
    )

    # Post-processing on Host (CPU)
    # Buffer is small (65536 * 6 * 8 bytes ≈ 3MB), so CPU scan is fast.
    out_cpu = out_buffer.cpu().view(N_KEYS, N_COLS)
    counts = out_cpu[:, 5]
    valid_mask = counts > 0
    valid_keys = torch.arange(N_KEYS)[valid_mask]
    valid_data = out_cpu[valid_mask]
    
    if valid_data.shape[0] == 0:
        # Return empty DataFrame with correct schema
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

    # Decode keys
    rf_codes_out = (valid_keys // 256).to(torch.int64).tolist()
    ls_codes_out = (valid_keys % 256).to(torch.int64).tolist()
    
    # Map codes to strings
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
    
    # Sort by (l_returnflag, l_linestatus) -> effectively by key since key = rf*256 + ls
    # valid_keys is already sorted because we scanned arange(N_KEYS) in order.
    # So no explicit sort needed.
    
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
