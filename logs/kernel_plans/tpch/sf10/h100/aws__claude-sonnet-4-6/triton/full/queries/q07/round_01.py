import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source — written to disk at import time
# ---------------------------------------------------------------------------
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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q7_fused_kernel(
    supp_ptr,        # int32: supplier nation code (0 or 1)
    cust_ptr,        # int32: customer nation code (0 or 1)
    ship_ptr,        # int32: shipdate in epoch days
    price_ptr,       # float64: l_extendedprice
    disc_ptr,        # float64: l_discount
    date_lo,         # int32 scalar: lower bound (inclusive)
    date_hi,         # int32 scalar: upper bound (inclusive)
    out_ptr,         # float64[8]: accumulator per group key
    n_elements,      # int32: total rows
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + project + scatter-add in one kernel pass.

    Group key encoding (matching host):
      key = supp * 4 + cust * 2 + year_offset
      where year_offset = year - 1995  (0 or 1)
      supp, cust in {0, 1}  => 8 possible groups

    Only groups where supp != cust are valid (cross-nation pairs).

    Year extraction uses Howard Hinnant civil_from_days algorithm,
    implemented in integer arithmetic to avoid fp precision issues.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load cheap integer columns first (gating)
    shipdate = tl.load(ship_ptr + offs, mask=mask, other=date_hi + 1)
    supp = tl.load(supp_ptr + offs, mask=mask, other=0)
    cust = tl.load(cust_ptr + offs, mask=mask, other=0)

    # Shipdate range filter
    keep = mask & (shipdate >= date_lo) & (shipdate <= date_hi)
    # Valid cross-nation pair: supp != cust
    keep = keep & (supp != cust)

    # Conditionally load expensive fp64 columns
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc  = tl.load(disc_ptr  + offs, mask=keep, other=0.0)

    # Compute volume
    volume = price * (1.0 - disc)

    # --- Howard Hinnant civil_from_days to extract year ---
    z = shipdate.to(tl.int64) + 719468
    # era = floor(z / 146097) — handle negatives
    era = tl.where(z >= 0, z, z - 146096) // 146097
    doe = (z - era * 146097).to(tl.int64)
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y   = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp  = (5 * doy + 2) // 153
    m   = tl.where(mp < 10, mp + 3, mp - 9)
    year = tl.where(m <= 2, y + 1, y).to(tl.int32)

    year_offset = year - 1995  # 0 or 1

    # Build group key: supp*4 + cust*2 + year_offset
    key = supp.to(tl.int64) * 4 + cust.to(tl.int64) * 2 + year_offset.to(tl.int64)

    # Scatter-add into 8 accumulators using tl.static_range
    # Each lane atomically adds its volume to the correct bucket
    # We iterate over 8 possible keys and mask each lane
    tl.static_for_range = None  # not needed; use explicit unroll

    val0 = tl.sum(tl.where(keep & (key == 0), volume, 0.0))
    val1 = tl.sum(tl.where(keep & (key == 1), volume, 0.0))
    val2 = tl.sum(tl.where(keep & (key == 2), volume, 0.0))
    val3 = tl.sum(tl.where(keep & (key == 3), volume, 0.0))
    val4 = tl.sum(tl.where(keep & (key == 4), volume, 0.0))
    val5 = tl.sum(tl.where(keep & (key == 5), volume, 0.0))
    val6 = tl.sum(tl.where(keep & (key == 6), volume, 0.0))
    val7 = tl.sum(tl.where(keep & (key == 7), volume, 0.0))

    tl.atomic_add(out_ptr + 0, val0)
    tl.atomic_add(out_ptr + 1, val1)
    tl.atomic_add(out_ptr + 2, val2)
    tl.atomic_add(out_ptr + 3, val3)
    tl.atomic_add(out_ptr + 4, val4)
    tl.atomic_add(out_ptr + 5, val5)
    tl.atomic_add(out_ptr + 6, val6)
    tl.atomic_add(out_ptr + 7, val7)
'''


def _load_kernels():
    """Write Triton kernel source to disk and import it."""
    tmpdir = tempfile.mkdtemp(prefix="q7_triton_")
    path = os.path.join(tmpdir, "_q7_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q7_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()  # load at import time — kernels ready before run_query


def _launch_q7(
    supp_t: torch.Tensor,
    cust_t: torch.Tensor,
    ship_t: torch.Tensor,
    price_t: torch.Tensor,
    disc_t: torch.Tensor,
    date_lo: int,
    date_hi: int,
) -> torch.Tensor:
    """
    Launch the fused Triton kernel.
    Returns float64 tensor of shape [8] (one per composite group key).
    Runs entirely on GPU in a single pass — memory-bound path with
    filter + project + per-group atomic accumulation fused into one kernel.
    """
    n = supp_t.numel()
    out = torch.zeros(8, dtype=torch.float64, device=supp_t.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q7_fused_kernel[grid](
        supp_t, cust_t, ship_t, price_t, disc_t,
        date_lo, date_hi,
        out, n,
    )
    return out


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_a: str = "FRANCE",
    nation_b: str = "GERMANY",
    shipdate_lo: str = "1995-01-01",
    shipdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT supp_nation, cust_nation, l_year, sum(volume) AS revenue
        FROM (
            SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation,
                   extract(year FROM l_shipdate) AS l_year,
                   l_extendedprice * (1 - l_discount) AS volume
            FROM supplier, lineitem, orders, customer, nation n1, nation n2
            WHERE s_suppkey = l_suppkey AND o_orderkey = l_orderkey
                  AND c_custkey = o_custkey AND s_nationkey = n1.n_nationkey
                  AND c_nationkey = n2.n_nationkey
                  AND ((n1.n_name='FRANCE' AND n2.n_name='GERMANY')
                    OR (n1.n_name='GERMANY' AND n2.n_name='FRANCE'))
                  AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
        ) AS shipping
        GROUP BY supp_nation, cust_nation, l_year
        ORDER BY supp_nation, cust_nation, l_year;

    Description:
        TPC-H Q7 — shipping revenue between two nation pairs by year.

        **cuDF path:** Multi-table joins (supplier → nation, customer → nation,
        lineitem → orders) to narrow rows to only the two relevant nations.
        String encoding to int codes done on GPU via cuDF.

        **Triton hot path:** One fused kernel over the filtered/joined result:
          • Filter by shipdate range and cross-nation validity (supp ≠ cust)
          • Conditional load of fp64 columns (price, discount) only for passing rows
          • Year extraction via Howard Hinnant's civil_from_days — integer arithmetic
          • Per-group block-level tl.sum + global tl.atomic_add into 8 accumulators
        Single HBM pass; avoids materializing filtered arrays or year columns.

    Params:
        tables (dict): cuDF DataFrames keyed by TPC-H table names.
        nation_a (str): First nation name (default FRANCE).
        nation_b (str): Second nation name (default GERMANY).
        shipdate_lo (str): Inclusive lower bound for l_shipdate (YYYY-MM-DD).
        shipdate_hi (str): Inclusive upper bound for l_shipdate (YYYY-MM-DD).

    Returns:
        cudf.DataFrame with columns: supp_nation, cust_nation, l_year, revenue.
    """
    df_supplier = tables["supplier"]
    df_lineitem  = tables["lineitem"]
    df_orders    = tables["orders"]
    df_customer  = tables["customer"]
    df_nation    = tables["nation"]

    # -----------------------------------------------------------------------
    # cuDF: filter nation table to the two relevant nations
    # -----------------------------------------------------------------------
    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ]

    # -----------------------------------------------------------------------
    # cuDF: join supplier with nation → get supp_nation code per s_suppkey
    # Encode nation_a → 0, nation_b → 1
    # -----------------------------------------------------------------------
    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "s_nationkey", "n_name": "supp_nation"}),
        on="s_nationkey",
    )
    # encode: 0 = nation_a, 1 = nation_b
    sup["supp_code"] = (sup["supp_nation"] == nation_b).astype("int32")
    sup = sup[["s_suppkey", "supp_code"]]

    # -----------------------------------------------------------------------
    # cuDF: join customer with nation → get cust_nation code per c_custkey
    # -----------------------------------------------------------------------
    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "c_nationkey", "n_name": "cust_nation"}),
        on="c_nationkey",
    )
    cust["cust_code"] = (cust["cust_nation"] == nation_b).astype("int32")
    cust = cust[["c_custkey", "cust_code"]]

    # -----------------------------------------------------------------------
    # cuDF: lineitem → join supplier codes
    # -----------------------------------------------------------------------
    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate",
                       "l_extendedprice", "l_discount"]].merge(
        sup, left_on="l_suppkey", right_on="s_suppkey", how="inner"
    )

    # -----------------------------------------------------------------------
    # cuDF: orders → join customer codes
    # -----------------------------------------------------------------------
    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust, left_on="o_custkey", right_on="c_custkey", how="inner"
    )

    # -----------------------------------------------------------------------
    # cuDF: final join lineitem+supplier with orders+customer
    # -----------------------------------------------------------------------
    joined = li.merge(oc[["o_orderkey", "cust_code"]],
                      left_on="l_orderkey", right_on="o_orderkey", how="inner")

    # Drop rows where supp_code == cust_code (same nation — not a valid pair)
    joined = joined[joined["supp_code"] != joined["cust_code"]]

    if len(joined) == 0:
        return cudf.DataFrame({
            "supp_nation": cudf.Series([], dtype="object"),
            "cust_nation":  cudf.Series([], dtype="object"),
            "l_year":       cudf.Series([], dtype="int32"),
            "revenue":      cudf.Series([], dtype="float64"),
        })

    # -----------------------------------------------------------------------
    # Prepare tensors for Triton hot path
    # -----------------------------------------------------------------------
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    supp_t  = torch.as_tensor(joined["supp_code"].to_cupy(),        dtype=torch.int32)
    cust_t  = torch.as_tensor(joined["cust_code"].to_cupy(),        dtype=torch.int32)
    ship_t  = torch.as_tensor(
        (joined["l_shipdate"].astype("int64") // 86400).astype("int32").to_cupy(),
        dtype=torch.int32,
    )
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(),  dtype=torch.float64)
    disc_t  = torch.as_tensor(joined["l_discount"].to_cupy(),       dtype=torch.float64)

    # -----------------------------------------------------------------------
    # Triton fused kernel: single-pass filter + year-extract + scatter-add
    # -----------------------------------------------------------------------
    revenue = _launch_q7(
        supp_t, cust_t, ship_t, price_t, disc_t,
        shipdate_lo_days, shipdate_hi_days,
    )

    # -----------------------------------------------------------------------
    # Build output from the 8-element accumulator
    # Group key: supp*4 + cust*2 + year_offset
    # -----------------------------------------------------------------------
    group_ids  = torch.arange(8, dtype=torch.int64, device=revenue.device)
    out_supp   = (group_ids // 4).to(torch.int32)
    out_cust   = ((group_ids // 2) % 2).to(torch.int32)
    out_year   = (group_ids % 2).to(torch.int32) + 1995

    # Valid pairs: supp != cust (cross-nation), and non-zero revenue
    valid = (out_supp != out_cust) & (revenue > 0.0)

    out_supp_v = out_supp[valid].cpu().numpy()
    out_cust_v = out_cust[valid].cpu().numpy()
    out_year_v = out_year[valid].cpu().numpy()
    rev_v      = revenue[valid].cpu().numpy()

    supp_names = [nation_a if v == 0 else nation_b for v in out_supp_v]
    cust_names = [nation_a if v == 0 else nation_b for v in out_cust_v]

    result = cudf.DataFrame({
        "supp_nation": cudf.Series(supp_names),
        "cust_nation": cudf.Series(cust_names),
        "l_year":      cudf.Series(out_year_v.astype("int32")),
        "revenue":     cudf.Series(rev_v),
    })

    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
