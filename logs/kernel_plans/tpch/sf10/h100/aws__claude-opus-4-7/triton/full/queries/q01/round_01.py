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

# TPC-H Q1: filter on l_shipdate, then group-by (l_returnflag, l_linestatus).
# Reference data has at most a few groups (3 returnflags x 2 linestatuses = 6).
# We allocate a fixed 16-slot accumulator table indexed by (rf_code * 4 + ls_code)
# assuming rf_code in [0..3] and ls_code in [0..3]. Per-block local accumulation
# in registers, then one atomic_add per (group, metric) at block end.
#
# Metrics per group:
#   0: sum_qty
#   1: sum_base_price
#   2: sum_disc_price
#   3: sum_charge
#   4: sum_disc
#   5: count_order
# => 6 metrics x NSLOTS slots. Layout: [metric, slot] row-major (metric * NSLOTS + slot).

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 3, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q1_kernel(
    rf_ptr, ls_ptr,
    qty_ptr, price_ptr, disc_ptr, tax_ptr,
    shipdate_ptr,
    shipdate_hi,
    out_ptr,
    n_elements,
    NSLOTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=shipdate_hi + 1)
    keep = mask & (shipdate <= shipdate_hi)

    rf = tl.load(rf_ptr + offs, mask=keep, other=0)
    ls = tl.load(ls_ptr + offs, mask=keep, other=0)
    qty = tl.load(qty_ptr + offs, mask=keep, other=0.0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    tax = tl.load(tax_ptr + offs, mask=keep, other=0.0)

    one = 1.0
    disc_price = price * (one - disc)
    charge = disc_price * (one + tax)

    # Group slot index. rf in [0..3], ls in [0..3] => slot in [0..15].
    slot = rf * 4 + ls

    # Loop over slots, accumulate per-block sums in registers, atomic-add once per slot.
    for s in tl.static_range(0, NSLOTS):
        sel = keep & (slot == s)
        qty_s = tl.sum(tl.where(sel, qty, 0.0))
        price_s = tl.sum(tl.where(sel, price, 0.0))
        dp_s = tl.sum(tl.where(sel, disc_price, 0.0))
        ch_s = tl.sum(tl.where(sel, charge, 0.0))
        disc_s = tl.sum(tl.where(sel, disc, 0.0))
        cnt_s = tl.sum(tl.where(sel, 1.0, 0.0))

        # Only emit atomics if there's nonzero contribution (cheap branch).
        any_hit = cnt_s > 0.0
        if any_hit:
            tl.atomic_add(out_ptr + 0 * NSLOTS + s, qty_s)
            tl.atomic_add(out_ptr + 1 * NSLOTS + s, price_s)
            tl.atomic_add(out_ptr + 2 * NSLOTS + s, dp_s)
            tl.atomic_add(out_ptr + 3 * NSLOTS + s, ch_s)
            tl.atomic_add(out_ptr + 4 * NSLOTS + s, disc_s)
            tl.atomic_add(out_ptr + 5 * NSLOTS + s, cnt_s)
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

_NSLOTS = 16  # rf in [0..3], ls in [0..3]


def run_query(tables: dict[str, cudf.DataFrame], shipdate_hi: str = "1998-09-02") -> cudf.DataFrame:
    """
    SQL: SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty,
         sum(l_extendedprice) AS sum_base_price,
         sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
         sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
         avg(l_quantity) AS avg_qty, avg(l_extendedprice) AS avg_price,
         avg(l_discount) AS avg_disc, count(*) AS count_order
         FROM lineitem WHERE l_shipdate <= CAST('1998-09-02' AS date)
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus.

    Description:
      - cuDF: encode l_returnflag, l_linestatus to small int8 category codes (a few
        unique values), epoch-day conversion for l_shipdate.
      - Triton (hot path): one fused kernel does filter + project + group-by aggregate
        with a fixed 16-slot accumulator table. Per-block reduction via tl.sum then
        a single tl.atomic_add per group/metric — minimal HBM traffic and minimal
        atomic contention (memory-bound scan over ~60M rows).
      - Host: small (<=16 row) decode of accumulators into the final cudf DataFrame
        sorted by (l_returnflag, l_linestatus).

    Params:
      shipdate_hi (str): upper-bound ship date filter.
    """
    df_lineitem = tables["lineitem"]

    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Categorical encode rf / ls (very small cardinality)
    rf_codes_series = df_lineitem["l_returnflag"].astype("category")
    ls_codes_series = df_lineitem["l_linestatus"].astype("category")
    rf_categories = rf_codes_series.cat.categories.to_pandas().tolist()
    ls_categories = ls_codes_series.cat.categories.to_pandas().tolist()

    assert len(rf_categories) <= 4, "rf cardinality exceeds slot table"
    assert len(ls_categories) <= 4, "ls cardinality exceeds slot table"

    rf_t = torch.as_tensor(rf_codes_series.cat.codes.astype("int32").to_cupy())
    ls_t = torch.as_tensor(ls_codes_series.cat.codes.astype("int32").to_cupy())

    qty_t = torch.as_tensor(df_lineitem["l_quantity"].to_cupy(), dtype=torch.float64)
    price_t = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)
    tax_t = torch.as_tensor(df_lineitem["l_tax"].to_cupy(), dtype=torch.float64)
    shipdate_t = torch.as_tensor(
        ((df_lineitem["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    n = qty_t.numel()
    device = qty_t.device

    # Layout: [6 metrics, NSLOTS]
    out = torch.zeros(6 * _NSLOTS, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q1_kernel[grid](
        rf_t, ls_t,
        qty_t, price_t, disc_t, tax_t,
        shipdate_t,
        shipdate_hi_days,
        out, n,
        _NSLOTS,
    )

    out_host = out.view(6, _NSLOTS).cpu().numpy()
    sum_qty_arr = out_host[0]
    sum_base_arr = out_host[1]
    sum_dp_arr = out_host[2]
    sum_ch_arr = out_host[3]
    sum_disc_arr = out_host[4]
    cnt_arr = out_host[5]

    # Collect non-empty groups, sorted by (rf_str, ls_str) to match ORDER BY.
    rows = []
    n_rf = len(rf_categories)
    n_ls = len(ls_categories)
    for rf_i in range(n_rf):
        for ls_i in range(n_ls):
            slot = rf_i * 4 + ls_i
            cnt = int(cnt_arr[slot])
            if cnt == 0:
                continue
            rows.append((
                rf_categories[rf_i],
                ls_categories[ls_i],
                float(sum_qty_arr[slot]),
                float(sum_base_arr[slot]),
                float(sum_dp_arr[slot]),
                float(sum_ch_arr[slot]),
                float(sum_qty_arr[slot]) / cnt,
                float(sum_base_arr[slot]) / cnt,
                float(sum_disc_arr[slot]) / cnt,
                cnt,
            ))

    rows.sort(key=lambda r: (r[0], r[1]))

    if rows:
        rf_col = [r[0] for r in rows]
        ls_col = [r[1] for r in rows]
        sum_qty_col = [r[2] for r in rows]
        sum_base_col = [r[3] for r in rows]
        sum_dp_col = [r[4] for r in rows]
        sum_ch_col = [r[5] for r in rows]
        avg_qty_col = [r[6] for r in rows]
        avg_price_col = [r[7] for r in rows]
        avg_disc_col = [r[8] for r in rows]
        cnt_col = [r[9] for r in rows]
    else:
        rf_col = ls_col = []
        sum_qty_col = sum_base_col = sum_dp_col = sum_ch_col = []
        avg_qty_col = avg_price_col = avg_disc_col = []
        cnt_col = []

    return cudf.DataFrame({
        "l_returnflag": cudf.Series(rf_col),
        "l_linestatus": cudf.Series(ls_col),
        "sum_qty": cudf.Series(sum_qty_col, dtype="float64"),
        "sum_base_price": cudf.Series(sum_base_col, dtype="float64"),
        "sum_disc_price": cudf.Series(sum_dp_col, dtype="float64"),
        "sum_charge": cudf.Series(sum_ch_col, dtype="float64"),
        "avg_qty": cudf.Series(avg_qty_col, dtype="float64"),
        "avg_price": cudf.Series(avg_price_col, dtype="float64"),
        "avg_disc": cudf.Series(avg_disc_col, dtype="float64"),
        "count_order": cudf.Series(cnt_col, dtype="int64"),
    })
