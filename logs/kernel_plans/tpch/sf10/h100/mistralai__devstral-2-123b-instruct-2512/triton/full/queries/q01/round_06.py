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
    reset_to_zero=["sum_qty_out", "sum_base_price_out", "sum_disc_price_out",
                   "sum_charge_out", "avg_qty_out", "avg_price_out",
                   "avg_disc_out", "count_order_out", "group_keys"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr, qty_ptr, price_ptr, disc_ptr, tax_ptr, ship_ptr,
    ship_hi, n_elements,
    sum_qty_out, sum_base_price_out, sum_disc_price_out, sum_charge_out,
    avg_qty_out, avg_price_out, avg_disc_out, count_order_out,
    group_keys,
    max_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load filter column
    ship_valid = tl.load(ship_ptr + offs, mask=mask, other=0).to(tl.int32)
    keep = mask & (ship_valid <= ship_hi)

    # Load all needed values
    rf = tl.load(rf_ptr + offs, mask=keep, other=0).to(tl.int64)
    ls = tl.load(ls_ptr + offs, mask=keep, other=0).to(tl.int64)
    qty = tl.load(qty_ptr + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)

    # Compute aggregates
    disc_price = price * (1.0 - disc)
    charge = disc_price * (1.0 + tax)
    group_key = rf * 256 + ls

    # Store results directly into output tensors
    tl.store(sum_qty_out + offs, qty, mask=keep)
    tl.store(sum_base_price_out + offs, price, mask=keep)
    tl.store(sum_disc_price_out + offs, disc_price, mask=keep)
    tl.store(sum_charge_out + offs, charge, mask=keep)
    tl.store(avg_qty_out + offs, qty, mask=keep)
    tl.store(avg_price_out + offs, price, mask=keep)
    tl.store(avg_disc_out + offs, disc, mask=keep)
    tl.store(count_order_out + offs, 1.0, mask=keep)
    tl.store(group_keys + offs, group_key, mask=keep)
'''

def _reduce_on_gpu(group_keys, sum_qty, sum_base_price, sum_disc_price, sum_charge,
                  avg_qty, avg_price, avg_disc, count_order, max_groups):
    # Get unique group keys
    unique_keys, inverse = torch.unique(group_keys, return_inverse=True)
    n_groups = min(unique_keys.shape[0], max_groups)

    # Initialize output tensors
    sum_qty_out = torch.zeros(n_groups, dtype=torch.float64, device=sum_qty.device)
    sum_base_price_out = torch.zeros(n_groups, dtype=torch.float64, device=sum_qty.device)
    sum_disc_price_out = torch.zeros(n_groups, dtype=torch.float64, device=sum_qty.device)
    sum_charge_out = torch.zeros(n_groups, dtype=torch.float64, device=sum_qty.device)
    count_order_out = torch.zeros(n_groups, dtype=torch.float64, device=sum_qty.device)
    avg_qty_out = torch.zeros(n_groups, dtype=torch.float64, device=sum_qty.device)
    avg_price_out = torch.zeros(n_groups, dtype=torch.float64, device=sum_qty.device)
    avg_disc_out = torch.zeros(n_groups, dtype=torch.float64, device=sum_qty.device)

    # Scatter add for sums
    sum_qty_out.scatter_add_(0, inverse, sum_qty)
    sum_base_price_out.scatter_add_(0, inverse, sum_base_price)
    sum_disc_price_out.scatter_add_(0, inverse, sum_disc_price)
    sum_charge_out.scatter_add_(0, inverse, sum_charge)
    avg_qty_out.scatter_add_(0, inverse, avg_qty)
    avg_price_out.scatter_add_(0, inverse, avg_price)
    avg_disc_out.scatter_add_(0, inverse, avg_disc)
    count_order_out.scatter_add_(0, inverse, count_order)

    # Compute averages
    avg_qty_out = torch.where(count_order_out > 0, avg_qty_out / count_order_out, 0.0)
    avg_price_out = torch.where(count_order_out > 0, avg_price_out / count_order_out, 0.0)
    avg_disc_out = torch.where(count_order_out > 0, avg_disc_out / count_order_out, 0.0)

    # Decode group keys
    rf_out = unique_keys[:n_groups] // 256
    ls_out = unique_keys[:n_groups] % 256

    return (
        rf_out, ls_out,
        sum_qty_out, sum_base_price_out, sum_disc_price_out, sum_charge_out,
        avg_qty_out, avg_price_out, avg_disc_out, count_order_out.to(torch.int64)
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
    Description: Optimized TPC-H Q1 using single Triton kernel. Fuses filtering, projection, and aggregation.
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
    max_groups = 128  # Reasonable upper bound for group count

    # Allocate output tensors
    sum_qty_out = torch.zeros(n, dtype=torch.float64, device=qty.device)
    sum_base_price_out = torch.zeros(n, dtype=torch.float64, device=qty.device)
    sum_disc_price_out = torch.zeros(n, dtype=torch.float64, device=qty.device)
    sum_charge_out = torch.zeros(n, dtype=torch.float64, device=qty.device)
    avg_qty_out = torch.zeros(n, dtype=torch.float64, device=qty.device)
    avg_price_out = torch.zeros(n, dtype=torch.float64, device=qty.device)
    avg_disc_out = torch.zeros(n, dtype=torch.float64, device=qty.device)
    count_order_out = torch.zeros(n, dtype=torch.float64, device=qty.device)
    group_keys = torch.zeros(n, dtype=torch.int64, device=qty.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        rf_codes, ls_codes, qty, price, disc, tax, ship_days,
        shipdate_hi_days, n,
        sum_qty_out, sum_base_price_out, sum_disc_price_out, sum_charge_out,
        avg_qty_out, avg_price_out, avg_disc_out, count_order_out,
        group_keys, max_groups
    )

    # Reduce aggregates on GPU
    rf_out, ls_out, sum_qty, sum_base_price, sum_disc_price, sum_charge, avg_qty, avg_price, avg_disc, count_order = _reduce_on_gpu(
        group_keys, sum_qty_out, sum_base_price_out, sum_disc_price_out, sum_charge_out,
        avg_qty_out, avg_price_out, avg_disc_out, count_order_out, max_groups
    )

    # Sort results by group key
    group_keys_sorted = rf_out * 256 + ls_out
    sort_order = torch.argsort(group_keys_sorted)
    rf_out = rf_out[sort_order]
    ls_out = ls_out[sort_order]
    sum_qty = sum_qty[sort_order]
    sum_base_price = sum_base_price[sort_order]
    sum_disc_price = sum_disc_price[sort_order]
    sum_charge = sum_charge[sort_order]
    avg_qty = avg_qty[sort_order]
    avg_price = avg_price[sort_order]
    avg_disc = avg_disc[sort_order]
    count_order = count_order[sort_order]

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
