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
# Triton kernel source: fused per-year market-share aggregation
# Two groups (years 1995, 1996) → 2-group atomics; memory-bound scan.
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
    reset_to_zero=["brazil_sum_ptr", "total_sum_ptr"],
)
@triton.jit
def _q8_agg_kernel(
    year_ptr,          # int32: o_year (1995 or 1996)
    volume_ptr,        # float64: l_extendedprice * (1 - l_discount)
    is_brazil_ptr,     # int8/bool: supplier nation == nation_name
    brazil_sum_ptr,    # float64[2]: output brazil volume per year
    total_sum_ptr,     # float64[2]: output total volume per year
    year_lo,           # int32 scalar: first year (e.g. 1995)
    n_elements,        # int32 scalar
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    year    = tl.load(year_ptr    + offs, mask=mask, other=0)
    vol     = tl.load(volume_ptr  + offs, mask=mask, other=0.0)
    is_braz = tl.load(is_brazil_ptr + offs, mask=mask, other=0)

    # group index: 0 → year_lo (1995), 1 → year_lo+1 (1996)
    grp = year - year_lo  # 0 or 1

    # --- group 0 ---
    g0 = mask & (grp == 0)
    bvol0 = tl.where(g0 & (is_braz != 0), vol, 0.0)
    tvol0 = tl.where(g0, vol, 0.0)
    tl.atomic_add(brazil_sum_ptr,     tl.sum(bvol0))
    tl.atomic_add(total_sum_ptr,      tl.sum(tvol0))

    # --- group 1 ---
    g1 = mask & (grp == 1)
    bvol1 = tl.where(g1 & (is_braz != 0), vol, 0.0)
    tvol1 = tl.where(g1, vol, 0.0)
    tl.atomic_add(brazil_sum_ptr + 1, tl.sum(bvol1))
    tl.atomic_add(total_sum_ptr  + 1, tl.sum(tvol1))
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q8_triton_")
    path = os.path.join(tmpdir, "_q8_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q8_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _query_core(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
    year_lo: int,
    year_hi: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused Triton scan: one pass over (o_year, volume, is_brazil) tensors.
    Groups are fixed to [year_lo, year_hi] (2 groups max for Q8's 2-year window).
    Memory-bound: single HBM read, no intermediate temporaries.
    """
    n = o_year.numel()
    n_groups = year_hi - year_lo + 1  # typically 2

    brazil_sum = torch.zeros(n_groups, dtype=torch.float64, device=volume.device)
    total_sum  = torch.zeros(n_groups, dtype=torch.float64, device=volume.device)

    # ensure contiguous and right dtypes
    year_t     = o_year.to(torch.int32).contiguous()
    vol_t      = volume.to(torch.float64).contiguous()
    is_braz_t  = is_brazil.to(torch.int8).contiguous()

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q8_agg_kernel[grid](
        year_t, vol_t, is_braz_t,
        brazil_sum, total_sum,
        year_lo, n,
    )

    mkt_share = brazil_sum / total_sum

    # Build output tensors for all years that exist in result
    years_out = torch.arange(year_lo, year_hi + 1, dtype=torch.int32, device=volume.device)
    return years_out, mkt_share


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT o_year,
               sum(CASE WHEN nation='BRAZIL' THEN volume ELSE 0 END)/sum(volume) AS mkt_share
        FROM (
            SELECT extract(year FROM o_orderdate) AS o_year,
                   l_extendedprice*(1-l_discount) AS volume,
                   n2.n_name AS nation
            FROM part, supplier, lineitem, orders, customer,
                 nation n1, nation n2, region
            WHERE p_partkey=l_partkey AND s_suppkey=l_suppkey
              AND l_orderkey=o_orderkey AND o_custkey=c_custkey
              AND c_nationkey=n1.n_nationkey
              AND n1.n_regionkey=r_regionkey AND r_name='AMERICA'
              AND s_nationkey=n2.n_nationkey
              AND o_orderdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
              AND p_type='ECONOMY ANODIZED STEEL'
        ) AS all_nations
        GROUP BY o_year ORDER BY o_year;

    Description:
        TPC-H Q8 — market share of a given nation within a region for a specific
        part type over a two-year window.

        Pipeline:
          1. cuDF: join-filter pipeline (part→lineitem, orders, customer, region,
             supplier nation) to produce a narrow result set with columns
             (o_year int32, volume float64, is_brazil int8).
          2. Triton fused kernel (_q8_agg_kernel): single memory-bound scan over
             the three tensors; two fixed groups (year_lo / year_lo+1); uses
             tl.atomic_add per group — no intermediate scatter, no torch.unique.
             Faster than eager PyTorch: one HBM pass, no extra allocations.

    Params:
        region_name (str): region filter for customer's nation (default "AMERICA").
        part_type (str): part type filter (default "ECONOMY ANODIZED STEEL").
        nation_name (str): nation whose market share is computed via supplier
            nation key (default "BRAZIL").
        orderdate_lo (str): order date lower bound inclusive (default "1995-01-01").
        orderdate_hi (str): order date upper bound inclusive (default "1996-12-31").
    """
    df_part     = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders   = tables["orders"]
    df_customer = tables["customer"]
    df_nation   = tables["nation"]
    df_region   = tables["region"]

    # --- date bounds as epoch days (int32) ---
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # --- region → n1 (customer side nations) ---
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    # --- customers in that region ---
    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    # --- filter orders by date range ---
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    # narrow to customers in region
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    # --- filter part by type ---
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # --- lineitem × part ---
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # --- lineitem × filtered orders ---
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    # --- supplier × nation n2 ---
    # Mark nation_name flag directly in cuDF (cheap on small dim tables)
    nation_n2 = df_nation[["n_nationkey", "n_name"]].copy()
    nation_n2["is_target"] = (nation_n2["n_name"] == nation_name).astype("int8")
    sup_n2 = df_supplier.merge(
        nation_n2, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "is_target"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "is_target"]
    ]

    # --- build tensors ---
    o_year_series = li["o_orderdate"].dt.year.astype("int32")
    o_year_t  = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)
    price_t   = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t    = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t  = price_t * (1.0 - disc_t)
    is_braz_t = torch.as_tensor(li["is_target"].to_cupy(), dtype=torch.int8)

    # derive year range from date bounds
    year_lo = pd.to_datetime(orderdate_lo).year
    year_hi = pd.to_datetime(orderdate_hi).year

    years_t, mkt_share_t = _query_core(o_year_t, volume_t, is_braz_t, year_lo, year_hi)

    return cudf.DataFrame({
        "o_year":    years_t,
        "mkt_share": mkt_share_t,
    })
