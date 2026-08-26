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
    year_ptr,        # int32 [N]
    volume_ptr,      # float64 [N]
    is_brazil_ptr,   # int8/bool [N]
    sum_brazil_ptr,  # float64 [num_groups]
    sum_total_ptr,   # float64 [num_groups]
    year_base,       # int32: minimum year
    n_elements,
    NUM_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    year = tl.load(year_ptr + offs, mask=mask, other=year_base)
    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0).to(tl.int1)

    gid = year - year_base

    for g in tl.static_range(0, NUM_GROUPS):
        in_group = mask & (gid == g)
        v_total = tl.where(in_group, volume, 0.0)
        v_brazil = tl.where(in_group & is_brazil, volume, 0.0)
        s_total = tl.sum(v_total)
        s_brazil = tl.sum(v_brazil)
        tl.atomic_add(sum_total_ptr + g, s_total)
        tl.atomic_add(sum_brazil_ptr + g, s_brazil)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-year market-share aggregation in one Triton kernel pass.

    Year range for Q8 is small (1995, 1996 => 2 groups). We compute
    year_base/num_groups via cheap min/max device reductions, then run a
    single fused kernel that:
      * loads year, volume, is_brazil once from HBM
      * does per-group block reductions via tl.sum
      * atomic_adds 2*NUM_GROUPS scalars total

    Replaces unique/scatter_add x2/where/argsort with one fused pass.
    """
    n = o_year.numel()
    device = volume.device
    if n == 0:
        empty_y = torch.empty(0, dtype=o_year.dtype, device=device)
        empty_v = torch.empty(0, dtype=torch.float64, device=device)
        return empty_y, empty_v

    year_min = int(o_year.min().item())
    year_max = int(o_year.max().item())
    num_groups = year_max - year_min + 1

    if is_brazil.dtype != torch.bool:
        is_brazil = is_brazil.to(torch.bool)

    sum_brazil = torch.zeros(num_groups, dtype=torch.float64, device=device)
    sum_total = torch.zeros(num_groups, dtype=torch.float64, device=device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q8_kernel[grid](
        o_year, volume, is_brazil,
        sum_brazil, sum_total,
        year_min, n,
        NUM_GROUPS=num_groups,
    )

    mkt_share = sum_brazil / sum_total
    years_full = torch.arange(
        year_min, year_min + num_groups,
        dtype=o_year.dtype, device=device,
    )
    nonempty = sum_total > 0
    return years_full[nonempty], mkt_share[nonempty]


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "AMERICA",
    part_type: str = "ECONOMY ANODIZED STEEL",
    nation_name: str = "BRAZIL",
    orderdate_lo: str = "1995-01-01",
    orderdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_year, sum(CASE WHEN nation='BRAZIL' THEN volume ELSE 0 END)/sum(volume) AS mkt_share
         FROM (...) GROUP BY o_year ORDER BY o_year;
    Description: TPC-H Q8 — market share of a given nation within a region for a specific part type over two years.
    Params:
        region_name (str): region filter for customer's nation.
        part_type (str): part type filter.
        nation_name (str): nation whose market share is computed (supplier nation).
        orderdate_lo (str): order date lower bound (inclusive).
        orderdate_hi (str): order date upper bound (inclusive).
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

    # --- Build small dim tables first (region -> n1 -> customer) ---
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ]
    # Customer keys in that region
    cust_r = df_customer.merge(
        n1, left_on="c_nationkey", right_on="n_nationkey"
    )[["c_custkey"]]

    # --- Filter orders by date and by customer-in-region; keep year ---
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    orders_f = orders_f.merge(
        cust_r, left_on="o_custkey", right_on="c_custkey"
    )[["o_orderkey", "o_orderdate"]]
    orders_f["o_year"] = orders_f["o_orderdate"].dt.year.astype("int32")
    orders_f = orders_f[["o_orderkey", "o_year"]]

    # --- Filter part ---
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # --- Filter lineitem by part first (very selective: ~1/N_TYPES) ---
    li = df_lineitem[["l_orderkey", "l_partkey", "l_suppkey",
                      "l_extendedprice", "l_discount"]].merge(
        part_f, left_on="l_partkey", right_on="p_partkey"
    )[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]]

    # Join with filtered orders -> drops most rows
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_year"]
    ]

    # Supplier -> nation name (only need is_brazil flag)
    sup_n = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]
    sup_n["is_brazil"] = (sup_n["n_name"] == nation_name)
    sup_n = sup_n[["s_suppkey", "is_brazil"]]

    li = li.merge(sup_n, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_year", "is_brazil"]
    ]

    # Build tensors
    o_year_t = torch.as_tensor(li["o_year"].to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t = price_t * (1.0 - disc_t)
    is_brazil_t = torch.as_tensor(li["is_brazil"].astype("bool").to_cupy())

    years_t, mkt_share_t = _query_core(o_year_t, volume_t, is_brazil_t)

    return cudf.DataFrame({
        "o_year": years_t,
        "mkt_share": mkt_share_t,
    })
