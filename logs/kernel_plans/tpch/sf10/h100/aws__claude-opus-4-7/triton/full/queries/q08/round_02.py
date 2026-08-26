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
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["sum_brazil_ptr", "sum_total_ptr"],
)
@triton.jit
def _q8_kernel(
    price_ptr,
    discount_ptr,
    year_ptr,
    is_brazil_ptr,
    sum_brazil_ptr,
    sum_total_ptr,
    year_base,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    year = tl.load(year_ptr + offs, mask=mask, other=0)
    isbr = tl.load(is_brazil_ptr + offs, mask=mask, other=0)

    volume = price * (1.0 - disc)

    is_y0 = mask & (year == year_base)
    is_y1 = mask & (year == (year_base + 1))
    is_brazil = isbr != 0

    s_t0 = tl.sum(tl.where(is_y0, volume, 0.0))
    s_t1 = tl.sum(tl.where(is_y1, volume, 0.0))
    s_b0 = tl.sum(tl.where(is_y0 & is_brazil, volume, 0.0))
    s_b1 = tl.sum(tl.where(is_y1 & is_brazil, volume, 0.0))

    tl.atomic_add(sum_total_ptr + 0, s_t0)
    tl.atomic_add(sum_total_ptr + 1, s_t1)
    tl.atomic_add(sum_brazil_ptr + 0, s_b0)
    tl.atomic_add(sum_brazil_ptr + 1, s_b1)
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


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q8.

    Description:
      cuDF builds the join graph (small after part_type / region / date filters);
      a single fused Triton kernel computes per-year totals and brazil totals in
      one pass over the surviving lineitem rows (memory-bound scan, fp64 atomics
      into 2-element accumulators).

      Optimizations vs reference:
        * Pre-filter customer/orders/supplier/nation in cuDF before the big
          lineitem<->part join: drives the lineitem join down to a small set.
        * Filter lineitem by part *first* (selectivity ~1/150 of part rows);
          orders are already date-filtered.
        * One fused Triton pass replaces unique/scatter_add/argsort eager ops.

    Params:
        region_name, part_type, nation_name, orderdate_lo, orderdate_hi: see SQL.
    """
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)
    year_base = int(pd.to_datetime(orderdate_lo).year)

    # part filter (small) — drives lineitem reduction
    part_f = df_part.loc[df_part["p_type"] == part_type, ["p_partkey"]]

    # region -> n1 nationkeys (customer side)
    region_f = df_region.loc[df_region["r_name"] == region_name, ["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ]

    # customers in region
    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n_nationkey")[
        ["c_custkey"]
    ]

    # orders date-filter then restrict to region customers
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    om = (o_days >= lo_days) & (o_days <= hi_days)
    orders_f = df_orders.loc[om, ["o_orderkey", "o_custkey", "o_orderdate"]]
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]
    # year column once, in cuDF
    orders_f["o_year"] = orders_f["o_orderdate"].dt.year.astype("int32")
    orders_f = orders_f[["o_orderkey", "o_year"]]

    # supplier with brazil flag (tiny)
    brazil_nat = df_nation.loc[df_nation["n_name"] == nation_name, ["n_nationkey"]]
    brazil_nat = brazil_nat.assign(
        is_brazil=cudf.Series([1], dtype="int8").repeat(len(brazil_nat)).reset_index(drop=True)
    ) if False else brazil_nat
    # simpler: compute is_brazil on supplier directly
    sup = df_supplier[["s_suppkey", "s_nationkey"]].copy()
    sup["is_brazil"] = (sup["s_nationkey"].isin(brazil_nat["n_nationkey"])).astype("int8")
    sup = sup[["s_suppkey", "is_brazil"]]

    # lineitem first joined with part (biggest reduction)
    li = df_lineitem[["l_orderkey", "l_partkey", "l_suppkey", "l_extendedprice", "l_discount"]]
    li = li.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]
    # then orders (already filtered; brings o_year)
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_year"]
    ]
    # then supplier (brings is_brazil)
    li = li.merge(sup, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_year", "is_brazil"]
    ]

    n = len(li)
    device_idx = 0
    if n == 0:
        years_out = cudf.Series([year_base, year_base + 1], dtype="int32")
        share_out = cudf.Series([0.0, 0.0], dtype="float64")
        return cudf.DataFrame({"o_year": years_out, "mkt_share": share_out})

    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    year_t = torch.as_tensor(li["o_year"].to_cupy(), dtype=torch.int32)
    is_brazil_t = torch.as_tensor(li["is_brazil"].to_cupy(), dtype=torch.int8)

    device = price_t.device
    sum_brazil = torch.zeros(2, dtype=torch.float64, device=device)
    sum_total = torch.zeros(2, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q8_kernel[grid](
        price_t, disc_t, year_t, is_brazil_t,
        sum_brazil, sum_total,
        year_base, n,
    )

    mkt_share = sum_brazil / sum_total
    years_out = torch.tensor([year_base, year_base + 1], dtype=torch.int32, device=device)

    return cudf.DataFrame({
        "o_year": years_out,
        "mkt_share": mkt_share,
    })
