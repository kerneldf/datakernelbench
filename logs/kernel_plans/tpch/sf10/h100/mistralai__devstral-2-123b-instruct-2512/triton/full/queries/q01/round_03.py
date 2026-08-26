import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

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
    reset_to_zero=["sum_qty_ptr", "sum_base_price_ptr", "sum_disc_price_ptr",
                   "sum_charge_ptr", "avg_qty_ptr", "avg_price_ptr", "avg_disc_ptr",
                   "count_order_ptr", "group_keys_ptr"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr, qty_ptr, price_ptr, disc_ptr, tax_ptr, ship_ptr,
    ship_hi, n_elements,
    sum_qty_ptr, sum_base_price_ptr, sum_disc_price_ptr, sum_charge_ptr,
    avg_qty_ptr, avg_price_ptr, avg_disc_ptr, count_order_ptr,
    group_keys_ptr, max_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    ship_valid = tl.load(ship_ptr + offs, mask=mask, other=0).to(tl.int32)
    keep = mask & (ship_valid <= ship_hi)

    rf = tl.load(rf_ptr + offs, mask=keep, other=0).to(tl.int64)
    ls = tl.load(ls_ptr + offs, mask=keep, other=0).to(tl.int64)
    qty = tl.load(qty_ptr + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)

    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)

    group_key = rf * 256 + ls

    tl.store(group_keys_ptr + offs, group_key, mask=keep)
    tl.store(sum_qty_ptr + offs, qty, mask=keep)
    tl.store(sum_base_price_ptr + offs, price, mask=keep)
    tl.store(sum_disc_price_ptr + offs, disc_price, mask=keep)
    tl.store(sum_charge_ptr + offs, charge, mask=keep)
    tl.store(avg_qty_ptr + offs, qty, mask=keep)
    tl.store(avg_price_ptr + offs, price, mask=keep)
    tl.store(avg_disc_ptr + offs, disc, mask=keep)
    tl.store(count_order_ptr + offs, 1.0, mask=keep)
'''

def _reduce_aggregates(
    group_keys, values,
    max_groups: int,
):
    unique_keys, inverse = torch.unique(group_keys, return_inverse=True)
    n_groups = unique_keys.shape[0]

    summed = torch.zeros((n_groups, 8), dtype=torch.float64, device=values.device)
    summed.scatter_add_(0, inverse.unsqueeze(1).expand(-1, 8), values)

    counts = torch.zeros(n_groups, dtype=torch.int64, device=values.device)
    counts.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))

    rf_out = (unique_keys // 256).to(torch.int64)
    ls_out = (unique_keys % 256).to(torch.int64)

    order = torch.argsort(unique_keys)

    return (
        rf_out[order],
        ls_out[order],
        summed[order, 0], summed[order, 1], summed[order, 2], summed[order, 3],
        summed[order, 4] / counts[order].to(torch.float64),
        summed[order, 5] / counts[order].to(torch.float64),
        summed[order, 6] / counts[order].to(torch.float64),
        counts[order],
    )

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
    Description: TPC-H Q1 pricing summary report. Uses a single Triton kernel to filter rows and store values for aggregation.
    Params: shipdate_hi (str): upper-bound ship date as string.
    """
    df = tables["lineitem"]
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Encode string columns
    rf_cat = df["l_returnflag"].astype("category")
    ls_cat = df["l_linestatus"].astype("category")
    rf_categories = rf_cat.cat.categories.to_pandas().tolist()
    ls_categories = ls_cat.cat.categories.to_pandas().tolist()

    # Convert to tensors
    rf_codes = torch.as_tensor(rf_cat.cat.codes.astype("int32").to_cupy())
    ls_codes = torch.as_tensor(ls_cat.cat.codes.astype("int32").to_cupy())
    qty = torch.as_tensor(df["l_quantity"].to_cupy(), dtype=torch.float64)
    price = torch.as_tensor(df["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc = torch.as_tensor(df["l_discount"].to_cupy(), dtype=torch.float64)
    tax = torch.as_tensor(df["l_tax"].to_cupy(), dtype=torch.float64)
    ship_days = torch.as_tensor(((df["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy())

    n = qty.numel()
    max_groups = min(n, 128)

    # Allocate output tensors
    group_keys = torch.zeros(n, dtype=torch.int64, device=qty.device)
    sum_qty = torch.zeros(n, dtype=torch.float64, device=qty.device)
    sum_base_price = torch.zeros(n, dtype=torch.float64, device=qty.device)
    sum_disc_price = torch.zeros(n, dtype=torch.float64, device=qty.device)
    sum_charge = torch.zeros(n, dtype=torch.float64, device=qty.device)
    avg_qty = torch.zeros(n, dtype=torch.float64, device=qty.device)
    avg_price = torch.zeros(n, dtype=torch.float64, device=qty.device)
    avg_disc = torch.zeros(n, dtype=torch.float64, device=qty.device)
    count_order = torch.zeros(n, dtype=torch.float64, device=qty.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        rf_codes, ls_codes, qty, price, disc, tax, ship_days,
        shipdate_hi_days, n,
        sum_qty, sum_base_price, sum_disc_price, sum_charge,
        avg_qty, avg_price, avg_disc, count_order,
        group_keys, max_groups,
    )

    # Reduce aggregates on GPU
    rf_out, ls_out, sum_qty, sum_base_price, sum_disc_price, sum_charge, avg_qty, avg_price, avg_disc, count_order = _reduce_aggregates(
        group_keys[:n], torch.stack([sum_qty, sum_base_price, sum_disc_price, sum_charge,
                                    avg_qty, avg_price, avg_disc, count_order], dim=1),
        max_groups
    )

    rf_strs = [rf_categories[i] for i in rf_out.cpu().tolist()]
    ls_strs = [ls_categories[i] for i in ls_out.cpu().tolist()]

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
