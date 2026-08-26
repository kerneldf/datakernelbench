import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q7_kernel(
    supp_ptr,        # int8: 0=nation_a, 1=nation_b, -1=invalid
    cust_ptr,        # int8
    shipdate_ptr,    # int32 epoch days
    price_ptr,       # float64
    discount_ptr,    # float64
    date_lo,
    date_hi,
    out_ptr,         # float64[4]: groups indexed by 2*supp + (year-1995)
                     # only (supp=0,cust=1) and (supp=1,cust=0) are valid pairs
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    supp = tl.load(supp_ptr + offs, mask=mask, other=-1).to(tl.int32)
    cust = tl.load(cust_ptr + offs, mask=mask, other=-1).to(tl.int32)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=0)

    # Valid nation pair: (supp=0,cust=1) or (supp=1,cust=0); both nonneg & supp != cust
    valid_nation = (supp >= 0) & (cust >= 0) & (supp != cust)

    # Date range filter
    in_range = (shipdate >= date_lo) & (shipdate <= date_hi)

    # Year extraction via Hinnant civil_from_days, but we only need year.
    # 1995-01-01 days = 9131, 1996-12-31 days = 9861
    # 1996-01-01 days = 9496
    # Year is 1995 if shipdate < 9496, else 1996.
    # But to be safe with arbitrary date bounds, do proper year calc.
    days = shipdate.to(tl.int64) + 719468
    era = tl.where(days >= 0, days, days - 146096) // 146097
    doe = days - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    m = tl.where(mp < 10, mp + 3, mp - 9)
    year = tl.where(m <= 2, y + 1, y).to(tl.int32)

    keep = mask & valid_nation & in_range

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)
    volume = price * (1.0 - discount)

    # 4 groups: idx = 2*supp + (year - 1995). For invalid year (out of range), keep is false.
    year_off = year - 1995
    # year_off is 0 or 1 within the date range we use; clamp safely
    year_valid = (year_off >= 0) & (year_off <= 1)
    keep2 = keep & year_valid

    idx = 2 * supp + year_off

    # Per-group reduce
    for g in tl.static_range(0, 4):
        sel = keep2 & (idx == g)
        s = tl.sum(tl.where(sel, volume, 0.0))
        tl.atomic_add(out_ptr + g, s)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q7_triton_")
    path = os.path.join(tmpdir, "_q7_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q7_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def run_query(
    tables: dict,
    nation_a: str = "FRANCE",
    nation_b: str = "GERMANY",
    shipdate_lo: str = "1995-01-01",
    shipdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q7 - Shipping revenue between two nation pairs by year.

    Description:
      cuDF performs the multi-way joins (supplier-nation, customer-nation,
      lineitem-supplier, orders-customer, lineitem-orders) and produces a
      joined table with encoded nation codes (0/1) for supp and cust plus
      shipdate as int32 epoch days. A single fused Triton kernel then does
      filter (date range + valid nation pair) -> project (volume = price*(1-disc))
      -> year extraction (Hinnant civil_from_days) -> group reduce into 4
      fixed buckets indexed by (supp, year-1995). Only the two valid pair
      orientations contribute, so we use 4 buckets (2 supp x 2 year) instead
      of 8 and skip the cust dimension since cust is determined by supp.
      One memory-bound pass over the joined columns; per-group atomics on
      4 fp64 cells.

    Params:
      nation_a (str): first nation name.
      nation_b (str): second nation name.
      shipdate_lo (str): inclusive lower bound for l_shipdate.
      shipdate_hi (str): inclusive upper bound for l_shipdate.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    # Restrict nations
    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ]

    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "s_nationkey", "n_name": "supp_nation"}),
        on="s_nationkey",
    )
    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "c_nationkey", "n_name": "cust_nation"}),
        on="c_nationkey",
    )

    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Pre-filter lineitem by date range to shrink before joins
    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    li_days = (li["l_shipdate"].astype("int64") // 86400).astype("int32")
    li = li[(li_days >= shipdate_lo_days) & (li_days <= shipdate_hi_days)]

    li = li.merge(sup[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")

    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey"
    )

    joined = li.merge(oc[["o_orderkey", "cust_nation"]], left_on="l_orderkey", right_on="o_orderkey")

    # Encode nation names: nation_a -> 0, nation_b -> 1
    supp_code = (joined["supp_nation"] == nation_b).astype("int8")
    cust_code = (joined["cust_nation"] == nation_b).astype("int8")

    l_shipdate_days = (joined["l_shipdate"].astype("int64") // 86400).astype("int32")

    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int8)
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int8)
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    n = price_t.numel()
    out = torch.zeros(4, dtype=torch.float64, device=price_t.device)

    if n > 0:
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _K._q7_kernel[grid](
            supp_t, cust_t, ship_t, price_t, disc_t,
            shipdate_lo_days, shipdate_hi_days,
            out, n,
        )

    rev = out.cpu().numpy()
    # Buckets: idx = 2*supp + (year - 1995)
    # supp=0 -> nation_a is supp, cust must be nation_b (only valid pair)
    # supp=1 -> nation_b is supp, cust must be nation_a
    rows = []
    for supp_v in (0, 1):
        cust_v = 1 - supp_v
        supp_name = nation_a if supp_v == 0 else nation_b
        cust_name = nation_a if cust_v == 0 else nation_b
        for yoff in (0, 1):
            r = float(rev[2 * supp_v + yoff])
            if r > 0.0:
                rows.append((supp_name, cust_name, 1995 + yoff, r))

    if not rows:
        result = cudf.DataFrame({
            "supp_nation": cudf.Series([], dtype="object"),
            "cust_nation": cudf.Series([], dtype="object"),
            "l_year": cudf.Series([], dtype="int32"),
            "revenue": cudf.Series([], dtype="float64"),
        })
    else:
        result = cudf.DataFrame({
            "supp_nation": cudf.Series([r[0] for r in rows]),
            "cust_nation": cudf.Series([r[1] for r in rows]),
            "l_year": cudf.Series([r[2] for r in rows], dtype="int32"),
            "revenue": cudf.Series([r[3] for r in rows], dtype="float64"),
        })

    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
