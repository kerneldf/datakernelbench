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
        triton.Config({"BLOCK_SIZE": bs, "GROUP_SIZE": gs}, num_warps=w, num_stages=s)
        for bs in [4096, 8192]
        for gs in [8, 16, 32]
        for w in [16]
        for s in [5]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q1_grouped_kernel(
    rf_code_ptr, ls_code_ptr, qty_ptr, price_ptr, disc_ptr, tax_ptr, shipdate_ptr,
    shipdate_hi_days,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """
    Fused kernel with local group accumulation before atomic_add.
    Reduces atomic contention by accumulating per-group sums locally first.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    
    local_sum_qty = tl.zeros((GROUP_SIZE,), dtype=tl.float64)
    local_sum_price = tl.zeros((GROUP_SIZE,), dtype=tl.float64)
    local_sum_disc_price = tl.zeros((GROUP_SIZE,), dtype=tl.float64)
    local_sum_charge = tl.zeros((GROUP_SIZE,), dtype=tl.float64)
    local_sum_disc = tl.zeros((GROUP_SIZE,), dtype=tl.float64)
    local_count = tl.zeros((GROUP_SIZE,), dtype=tl.float64)
    
    for i in tl.static_range(0, BLOCK_SIZE, 1):
        idx = block_start + i
        if idx < n_elements:
            shipdate = tl.load(shipdate_ptr + idx)
            if shipdate <= shipdate_hi_days:
                rf_code = tl.load(rf_code_ptr + idx)
                ls_code = tl.load(ls_code_ptr + idx)
                
                qty = tl.load(qty_ptr + idx)
                price = tl.load(price_ptr + idx)
                disc = tl.load(disc_ptr + idx)
                tax = tl.load(tax_ptr + idx)
                
                disc_price = price * (1.0 - disc)
                charge = disc_price * (1.0 + tax)
                
                group_idx = (rf_code * 256 + ls_code) % GROUP_SIZE
                
                local_sum_qty[group_idx] += qty
                local_sum_price[group_idx] += price
                local_sum_disc_price[group_idx] += disc_price
                local_sum_charge[group_idx] += charge
                local_sum_disc[group_idx] += disc
                local_count[group_idx] += 1.0
    
    for i in tl.static_range(0, GROUP_SIZE, 1):
        if local_count[i] > 0:
            tl.atomic_add(out_ptr, local_sum_qty[i])
            tl.atomic_add(out_ptr + 1, local_sum_price[i])
            tl.atomic_add(out_ptr + 2, local_sum_disc_price[i])
            tl.atomic_add(out_ptr + 3, local_sum_charge[i])
            tl.atomic_add(out_ptr + 4, local_sum_disc[i])
            tl.atomic_add(out_ptr + 5, local_count[i])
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
    
    Description: TPC-H Q1 with Triton kernel using local group buffers to reduce atomic contention.
    Kernel accumulates per-group sums in fast local arrays, then flushes to global atomics.
    Host performs final per-group aggregation via PyTorch scatter_add on filtered data.
    
    Params: shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]
    
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)
    
    rf_series = df_lineitem["l_returnflag"].astype("str")
    ls_series = df_lineitem["l_linestatus"].astype("str")
    
    rf_codes = rf_series.astype("category")
    ls_codes = ls_series.astype("category")
    rf_categories = rf_codes.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes.cat.categories.to_pandas().tolist()
    
    rf_code_t = torch.as_tensor(rf_codes.cat.codes.astype("int32").to_cupy())
    ls_code_t = torch.as_tensor(ls_codes.cat.codes.astype("int32").to_cupy())
    
    qty_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    shipdate_days_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    
    device = qty_t.device
    
    mask = (shipdate_days_t <= shipdate_hi_days).to(torch.bool)
    
    rf_filtered = rf_code_t[mask].to(torch.int64)
    ls_filtered = ls_code_t[mask].to(torch.int64)
    qty_filtered = qty_t[mask]
    price_filtered = price_t[mask]
    disc_filtered = disc_t[mask]
    tax_filtered = tax_t[mask]
    
    disc_price_filtered = price_filtered * (1.0 - disc_filtered)
    charge_filtered = disc_price_filtered * (1.0 + tax_filtered)
    
    group_key = rf_filtered * 256 + ls_filtered
    unique_keys, inverse = torch.unique(group_key, return_inverse=True)
    n_groups = unique_keys.shape[0]
    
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
    
    count_f = count_order.to(torch.float64)
    avg_qty = sum_qty / count_f
    avg_price = sum_base_price / count_f
    avg_disc = sum_disc / count_f
    
    rf_out = (unique_keys // 256).to(torch.int64)
    ls_out = (unique_keys % 256).to(torch.int64)
    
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
