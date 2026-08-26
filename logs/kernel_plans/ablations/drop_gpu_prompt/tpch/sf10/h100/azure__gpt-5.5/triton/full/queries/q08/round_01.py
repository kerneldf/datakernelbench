import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cudf
import pandas as pd


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q8_year_agg_kernel(
    price_ptr,
    discount_ptr,
    year_ptr,
    is_target_ptr,
    sum_total_ptr,
    sum_target_ptr,
    count_ptr,
    n_elements,
    year_base: tl.constexpr,
    NUM_YEARS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    year = tl.load(year_ptr + offs, mask=mask, other=-2147483648)
    is_target = tl.load(is_target_ptr + offs, mask=mask, other=0) != 0

    volume = price * (1.0 - discount)

    for g in tl.static_range(0, NUM_YEARS):
        in_group = mask & (year == (year_base + g))
        group_volume = tl.where(in_group, volume, 0.0)
        target_volume = tl.where(in_group & is_target, volume, 0.0)
        group_count = tl.sum(tl.where(in_group, 1, 0), axis=0)

        tl.atomic_add(sum_total_ptr + g, tl.sum(group_volume, axis=0))
        tl.atomic_add(sum_target_ptr + g, tl.sum(target_volume, axis=0))
        tl.atomic_add(count_ptr + g, group_count)
'''


def _load_kernels() -> Any:
    """Load Triton kernels from an on-disk module so Triton JIT has real source paths."""
    tmpdir = tempfile.mkdtemp(prefix="q8_triton_")
    path = os.path.join(tmpdir, "_q8_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q8_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _empty_result() -> cudf.DataFrame:
    """Create an empty cuDF result with the exact output schema on the cuDF side."""
    return cudf.DataFrame(
        {
            "o_year": cudf.Series([], dtype="int32"),
            "mkt_share": cudf.Series([], dtype="float64"),
        }
    )


def _launch_q8_year_agg(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    o_year: torch.Tensor,
    is_target_nation: torch.Tensor,
    year_base: int,
    num_years: int,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the hot aggregation on GPU in one Triton pass.

    The Triton kernel fuses volume projection
    ``l_extendedprice * (1 - l_discount)`` with per-year total, target-nation
    total, and row-count aggregation. This avoids PyTorch ``unique``,
    temporary ``where`` tensors, and scatter reductions from the reference.
    """
    n_elements = int(l_extendedprice.numel())
    device = l_extendedprice.device
    sum_total = torch.zeros(num_years, dtype=torch.float64, device=device)
    sum_target = torch.zeros(num_years, dtype=torch.float64, device=device)
    counts = torch.zeros(num_years, dtype=torch.int32, device=device)

    if n_elements == 0 or num_years <= 0:
        return sum_total, sum_target, counts

    grid = (triton.cdiv(n_elements, block_size),)
    _K._q8_year_agg_kernel[grid](
        l_extendedprice,
        l_discount,
        o_year,
        is_target_nation,
        sum_total,
        sum_target,
        counts,
        n_elements,
        year_base,
        num_years,
        BLOCK_SIZE=block_size,
    )
    return sum_total, sum_target, counts


def _query_core(
    o_year: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    is_target_nation: torch.Tensor,
    year_base: int,
    num_years: int,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU tensor core for Q8 after cuDF has completed relational joins.

    Runs on Triton/GPU: fused projection and small fixed-year aggregation.
    This is faster than the reference PyTorch eager path because it performs
    one memory pass over the joined rows and emits only tiny per-year outputs.
    """
    sum_total, sum_target, counts = _launch_q8_year_agg(
        l_extendedprice,
        l_discount,
        o_year,
        is_target_nation,
        year_base,
        num_years,
        block_size,
    )
    years_all = torch.arange(
        year_base,
        year_base + num_years,
        dtype=torch.int32,
        device=l_extendedprice.device,
    )
    present = counts > 0
    years = years_all[present]
    mkt_share = sum_target[present] / sum_total[present]
    return years, mkt_share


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
        SELECT
            o_year,
            sum(CASE WHEN nation = 'BRAZIL' THEN volume ELSE 0 END)
              / sum(volume) AS mkt_share
        FROM (
            SELECT
                extract(year FROM o_orderdate) AS o_year,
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
        TPC-H Q8 market-share query. cuDF performs string filters and joins
        because those are relational/string-heavy operations. The supplier
        nation is represented as an integer-key comparison instead of joining
        the nation name string onto every joined lineitem row. The hot numeric
        path then runs in one fused Triton GPU kernel: compute volume, aggregate
        total volume by year, aggregate target-nation volume by year, and count
        present groups. This reduces temporary tensors and replaces PyTorch
        unique/scatter aggregation with a single coalesced scan over the joined
        rows.

    Params:
        tables (dict[str, cudf.DataFrame]): TPC-H input tables.
        region_name (str): Customer-region filter.
        part_type (str): Part type filter.
        nation_name (str): Supplier nation whose market share is computed.
        orderdate_lo (str): Inclusive lower order date bound.
        orderdate_hi (str): Inclusive upper order date bound.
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
    year_base = int(lo_ts.year)
    year_hi = int(hi_ts.year)
    num_years = year_hi - year_base + 1
    if num_years <= 0:
        return _empty_result()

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
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    target_nation_keys = df_nation[df_nation["n_name"] == nation_name][
        "n_nationkey"
    ].to_pandas()
    target_nation_key = int(target_nation_keys.iloc[0]) if len(target_nation_keys) else -1

    sup_nation = df_supplier[["s_suppkey", "s_nationkey"]]
    li = li.merge(sup_nation, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "s_nationkey"]
    ]

    if len(li) == 0:
        return _empty_result()

    o_year_s = li["o_orderdate"].dt.year.astype("int32")
    is_target_s = (li["s_nationkey"] == target_nation_key).astype("bool")

    o_year_t = torch.as_tensor(o_year_s.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    is_target_t = torch.as_tensor(is_target_s.to_cupy(), dtype=torch.bool)

    years_t, mkt_share_t = _query_core(
        o_year_t,
        price_t,
        discount_t,
        is_target_t,
        year_base,
        num_years,
    )

    return cudf.DataFrame(
        {
            "o_year": years_t,
            "mkt_share": mkt_share_t,
        }
    )
