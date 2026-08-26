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
    reset_to_zero=["out_year_ptr", "out_brazil_ptr", "out_total_ptr"],
)
@triton.jit
def _q8_fused_kernel(
    o_year_ptr,
    volume_ptr,
    is_brazil_ptr,
    out_year_ptr,
    out_brazil_ptr,
    out_total_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: filter + project + group-by-aggregate for Q8.
    
    For each row:
      - Load o_year, volume, is_brazil
      - Group accumulate: sum(volume) and sum(volume if brazil else 0) per year
    
    Uses atomic_add for per-year aggregates (year is the key).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    o_year = tl.load(o_year_ptr + offs, mask=mask, other=-1)
    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0)
    
    keep = mask & (o_year >= 0)
    
    year_valid = tl.where(keep, o_year, 0)
    volume_valid = tl.where(keep, volume, 0.0)
    
    brazil_contrib = tl.where(keep & (is_brazil != 0), volume_valid, 0.0)
    
    tl.atomic_add(out_year_ptr + year_valid, tl.where(keep, 1, 0))
    tl.atomic_add(out_brazil_ptr + year_valid, brazil_contrib)
    tl.atomic_add(out_total_ptr + year_valid, volume_valid)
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
    """
    GPU-accelerated Q8 aggregation using Triton.
    
    Uses a fused kernel that performs group-by-aggregate in a single pass:
    - Accumulates volume per year
    - Accumulates brazil_volume (volume where is_brazil=True) per year
    - Computes market_share = brazil_volume / total_volume
    
    Returns: (years_sorted, mkt_share_sorted)
    """
    n = o_year.numel()
    
    max_year = 2100
    max_bucket = max_year + 1
    
    out_year_ct = torch.zeros(max_bucket, dtype=torch.int64, device=volume.device)
    out_brazil = torch.zeros(max_bucket, dtype=torch.float64, device=volume.device)
    out_total = torch.zeros(max_bucket, dtype=torch.float64, device=volume.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q8_fused_kernel[grid](
        o_year,
        volume,
        is_brazil.to(torch.int8),
        out_year_ct,
        out_brazil,
        out_total,
        n,
    )
    
    mask = out_year_ct > 0
    valid_years = torch.nonzero(mask, as_tuple=False).squeeze(-1).to(torch.int32)
    mkt_share = out_brazil[mask] / out_total[mask]
    
    order = torch.argsort(valid_years)
    return valid_years[order], mkt_share[order]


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
         FROM (SELECT extract(year FROM o_orderdate) AS o_year,
                      l_extendedprice*(1-l_discount) AS volume,
                      n2.n_name AS nation
               FROM part, supplier, lineitem, orders, customer, nation n1, nation n2, region
               WHERE p_partkey=l_partkey AND s_suppkey=l_suppkey AND l_orderkey=o_orderkey
                 AND o_custkey=c_custkey AND c_nationkey=n1.n_nationkey
                 AND n1.n_regionkey=r_regionkey AND r_name='AMERICA'
                 AND s_nationkey=n2.n_nationkey
                 AND o_orderdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
                 AND p_type='ECONOMY ANODIZED STEEL') AS all_nations
         GROUP BY o_year ORDER BY o_year;
    
    Description: TPC-H Q8 — market share of a given nation within a region for a specific part type.
    Uses a fused Triton kernel to aggregate volume per year in a single GPU pass, reducing HBM traffic
    and Python/cuDF overhead compared to eager scatter_add operations.
    
    Params:
        region_name (str): region filter for customer's nation (default 'AMERICA').
        part_type (str): part type filter (default 'ECONOMY ANODIZED STEEL').
        nation_name (str): nation whose market share is computed (default 'BRAZIL').
        orderdate_lo (str): order date lower bound inclusive (default '1995-01-01').
        orderdate_hi (str): order date upper bound inclusive (default '1996-12-31').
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

    sup_n2 = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"]
    ]

    o_year_series = (li["o_orderdate"].dt.year).astype("int32")
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t = price_t * (1.0 - disc_t)

    is_brazil_t = torch.as_tensor(
        (li["n_name"] == nation_name).astype("bool").to_cupy()
    )

    years_t, mkt_share_t = _query_core(o_year_t, volume_t, is_brazil_t)

    return cudf.DataFrame({
        "o_year": years_t,
        "mkt_share": mkt_share_t,
    })
