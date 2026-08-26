from __future__ import annotations

import importlib.util
import linecache
import os
import tempfile
import types

import cudf
import pandas as pd
import torch
import triton


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q8_year_reduce_kernel(
    year_ptr,
    price_ptr,
    discount_ptr,
    is_target_ptr,
    sum_total_ptr,
    sum_target_ptr,
    count_ptr,
    n_elements,
    year_lo,
    NUM_YEARS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    year = tl.load(year_ptr + offs, mask=mask, other=year_lo - 1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    target_raw = tl.load(is_target_ptr + offs, mask=mask, other=0)

    zero = price * 0.0
    one = zero + 1.0
    volume = price * (one - discount)
    target_keep = target_raw != 0

    for i in tl.static_range(0, NUM_YEARS):
        y = year_lo + i
        in_group = mask & (year == y)

        total_part = tl.sum(tl.where(in_group, volume, zero))
        target_part = tl.sum(tl.where(in_group & target_keep, volume, zero))
        count_part = tl.sum(tl.where(in_group, one, zero))

        tl.atomic_add(sum_total_ptr + i, total_part, sem="relaxed")
        tl.atomic_add(sum_target_ptr + i, target_part, sem="relaxed")
        tl.atomic_add(count_ptr + i, count_part, sem="relaxed")


@triton.jit
def _q8_year_reduce_atomic_kernel(
    year_ptr,
    price_ptr,
    discount_ptr,
    is_target_ptr,
    sum_total_ptr,
    sum_target_ptr,
    count_ptr,
    n_elements,
    year_lo,
    NUM_YEARS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    year = tl.load(year_ptr + offs, mask=mask, other=year_lo - 1)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    target_raw = tl.load(is_target_ptr + offs, mask=mask, other=0)

    idx = year - year_lo
    valid = mask & (idx >= 0) & (idx < NUM_YEARS)

    zero = price * 0.0
    one = zero + 1.0
    volume = price * (one - discount)
    target_volume = tl.where(target_raw != 0, volume, zero)

    tl.atomic_add(sum_total_ptr + idx, volume, mask=valid, sem="relaxed")
    tl.atomic_add(sum_target_ptr + idx, target_volume, mask=valid, sem="relaxed")
    tl.atomic_add(count_ptr + idx, one, mask=valid, sem="relaxed")
'''


def _load_kernels() -> types.ModuleType:
    """Write Triton kernels to a real Python file and import them for JIT compilation."""
    tmpdir = tempfile.mkdtemp(prefix="q8_triton_")
    path = os.path.join(tmpdir, "_q8_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)

    spec = importlib.util.spec_from_file_location("_q8_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create import spec for Triton Q8 kernels")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_year_reduce(
    o_year: torch.Tensor,
    price: torch.Tensor,
    discount: torch.Tensor,
    is_target: torch.Tensor,
    year_lo: int,
    num_years: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run on GPU with Triton.

    The kernel fuses volume projection, target-nation conditional aggregation, and
    year grouping into one pass over the post-join columns. This replaces eager
    PyTorch temporaries plus unique/scatter with coalesced loads and per-block
    reductions, which is faster for this memory-bound scan.
    """
    sum_total = torch.zeros(num_years, dtype=torch.float64, device=price.device)
    sum_target = torch.zeros(num_years, dtype=torch.float64, device=price.device)
    counts = torch.zeros(num_years, dtype=torch.float64, device=price.device)

    n_elements = int(price.numel())
    block_size = 2048
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    if num_years <= 32:
        _K._q8_year_reduce_kernel[grid](
            o_year,
            price,
            discount,
            is_target,
            sum_total,
            sum_target,
            counts,
            n_elements,
            year_lo,
            NUM_YEARS=num_years,
            BLOCK_SIZE=block_size,
            num_warps=8,
            num_stages=4,
        )
    else:
        _K._q8_year_reduce_atomic_kernel[grid](
            o_year,
            price,
            discount,
            is_target,
            sum_total,
            sum_target,
            counts,
            n_elements,
            year_lo,
            NUM_YEARS=num_years,
            BLOCK_SIZE=block_size,
            num_warps=8,
            num_stages=4,
        )

    return sum_total, sum_target, counts


def _query_core(
    o_year: torch.Tensor,
    price: torch.Tensor,
    discount: torch.Tensor,
    is_target: torch.Tensor,
    year_lo: int,
    year_hi: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run on GPU with Triton for the hot path and tiny PyTorch post-processing.

    Triton performs the memory-bound scan in one fused kernel: compute
    l_extendedprice * (1 - l_discount), add it to total yearly volume, and add it
    to target-nation yearly volume when the supplier nation matches. The returned
    tensors are sorted by year, matching SQL ORDER BY o_year.
    """
    device = price.device
    if year_hi < year_lo or price.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
        )

    num_years = int(year_hi - year_lo + 1)
    sum_total, sum_target, counts = _launch_year_reduce(
        o_year=o_year,
        price=price,
        discount=discount,
        is_target=is_target,
        year_lo=year_lo,
        num_years=num_years,
    )

    years = torch.arange(year_lo, year_hi + 1, dtype=torch.int32, device=device)
    valid = counts > 0.0
    years_out = years[valid]
    mkt_share = sum_target[valid] / sum_total[valid]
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
               sum(CASE WHEN nation = 'BRAZIL' THEN volume ELSE 0 END)
               / sum(volume) AS mkt_share
        FROM (
            SELECT extract(year FROM o_orderdate) AS o_year,
                   l_extendedprice * (1 - l_discount) AS volume,
                   n2.n_name AS nation
            FROM part, supplier, lineitem, orders, customer, nation n1,
                 nation n2, region
            WHERE p_partkey = l_partkey
              AND s_suppkey = l_suppkey
              AND l_orderkey = o_orderkey
              AND o_custkey = c_custkey
              AND c_nationkey = n1.n_nationkey
              AND n1.n_regionkey = r_regionkey
              AND r_name = 'AMERICA'
              AND s_nationkey = n2.n_nationkey
              AND o_orderdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
              AND p_type = 'ECONOMY ANODIZED STEEL'
        ) AS all_nations
        GROUP BY o_year
        ORDER BY o_year;

    Description:
        TPC-H Q8 market share. cuDF performs string filters and relational joins,
        which are convenient for dimension tables and join semantics. The final
        bulk projection/aggregation runs in a fused Triton GPU kernel: it scans
        only o_year, price, discount, and a precomputed supplier-nation boolean,
        computes volume in registers, and accumulates the two yearly sums without
        materializing volume, boolean masks, torch.unique, or scatter temporaries.
        This targets the memory-bound hot path by reducing HBM traffic and kernel
        round-trips while preserving float64 aggregation semantics.

    Params:
        tables (dict[str, cudf.DataFrame]): Input TPC-H tables keyed by table name.
        region_name (str): Region filter for the customer-side nation.
        part_type (str): Part type filter.
        nation_name (str): Supplier nation whose market share is computed.
        orderdate_lo (str): Inclusive order date lower bound.
        orderdate_hi (str): Inclusive order date upper bound.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_ts = pd.to_datetime(orderdate_lo)
    hi_ts = pd.to_datetime(orderdate_hi)
    lo_days = int(lo_ts.timestamp() // 86400)
    hi_days = int(hi_ts.timestamp() // 86400)
    year_lo = int(lo_ts.year)
    year_hi = int(hi_ts.year)

    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    orders_f["o_year"] = orders_f["o_orderdate"].dt.year.astype("int32")
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_year"]
    ]

    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_year"]
    ]

    nation_flag = df_nation[["n_nationkey"]].copy()
    nation_flag["is_target"] = df_nation["n_name"] == nation_name
    sup_n2 = df_supplier.merge(
        nation_flag, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "is_target"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_year", "is_target"]
    ]

    o_year_t = torch.as_tensor(li["o_year"].to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    is_target_t = torch.as_tensor(li["is_target"].to_cupy(), dtype=torch.bool)

    years_t, mkt_share_t = _query_core(
        o_year=o_year_t,
        price=price_t,
        discount=discount_t,
        is_target=is_target_t,
        year_lo=year_lo,
        year_hi=year_hi,
    )

    return cudf.DataFrame(
        {
            "o_year": years_t,
            "mkt_share": mkt_share_t,
        }
    )
