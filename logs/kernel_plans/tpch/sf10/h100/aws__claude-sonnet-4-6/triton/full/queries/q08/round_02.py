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
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["brazil_sum_ptr", "total_sum_ptr"],
)
@triton.jit
def _q8_agg_kernel(
    year_ptr,
    volume_ptr,
    is_brazil_ptr,
    brazil_sum_ptr,
    total_sum_ptr,
    year_lo,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    year    = tl.load(year_ptr      + offs, mask=mask, other=0)
    vol     = tl.load(volume_ptr    + offs, mask=mask, other=0.0)
    is_braz = tl.load(is_brazil_ptr + offs, mask=mask, other=0)

    grp = year - year_lo

    g0 = mask & (grp == 0)
    tl.atomic_add(brazil_sum_ptr,     tl.sum(tl.where(g0 & (is_braz != 0), vol, 0.0)))
    tl.atomic_add(total_sum_ptr,      tl.sum(tl.where(g0, vol, 0.0)))

    g1 = mask & (grp == 1)
    tl.atomic_add(brazil_sum_ptr + 1, tl.sum(tl.where(g1 & (is_braz != 0), vol, 0.0)))
    tl.atomic_add(total_sum_ptr  + 1, tl.sum(tl.where(g1, vol, 0.0)))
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
    n = o_year.numel()
    n_groups = year_hi - year_lo + 1

    brazil_sum = torch.zeros(n_groups, dtype=torch.float64, device=volume.device)
    total_sum  = torch.zeros(n_groups, dtype=torch.float64, device=volume.device)

    year_t    = o_year.to(torch.int32).contiguous()
    vol_t     = volume.to(torch.float64).contiguous()
    is_braz_t = is_brazil.to(torch.int8).contiguous()

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q8_agg_kernel[grid](
        year_t, vol_t, is_braz_t,
        brazil_sum, total_sum,
        year_lo, n,
    )

    mkt_share = brazil_sum / total_sum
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
        TPC-H Q8. cuDF handles joins/filters; Triton fused kernel does one-pass
        scan over (year, volume, is_brazil) tensors accumulating into 2 groups.

    Params:
        region_name: region filter for customer nation.
        part_type: part type filter.
        nation_name: nation for market share numerator.
        orderdate_lo: order date lower bound.
        orderdate_hi: order date upper bound.
    """
    df_part     = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders   = tables["orders"]
    df_customer = tables["customer"]
    df_nation   = tables["nation"]
    df_region   = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # region -> n1 nationkeys (customer side)
    region_key = int(df_region[df_region["r_name"] == region_name]["r_regionkey"].iloc[0])
    n1_keys = df_nation[df_nation["n_regionkey"] == region_key]["n_nationkey"]

    # customers in region
    cust_r = df_customer[df_customer["c_nationkey"].isin(n1_keys)][["c_custkey"]]

    # filter orders by date
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    # orders by region customers
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    # part filter
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # lineitem x part
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # lineitem x orders
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    # supplier nation flag
    nation_flag = df_nation[["n_nationkey", "n_name"]].copy()
    nation_flag["is_target"] = (nation_flag["n_name"] == nation_name).astype("int8")
    sup_n2 = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nation_flag[["n_nationkey", "is_target"]],
        left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "is_target"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "is_target"]
    ]

    # tensors
    o_year_t  = torch.as_tensor(
        li["o_orderdate"].dt.year.astype("int32").to_cupy(), dtype=torch.int32
    )
    price_t   = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t    = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t  = price_t * (1.0 - disc_t)
    is_braz_t = torch.as_tensor(li["is_target"].to_cupy(), dtype=torch.int8)

    year_lo = pd.to_datetime(orderdate_lo).year
    year_hi = pd.to_datetime(orderdate_hi).year

    years_t, mkt_share_t = _query_core(o_year_t, volume_t, is_braz_t, year_lo, year_hi)

    return cudf.DataFrame({
        "o_year":    years_t,
        "mkt_share": mkt_share_t,
    })
