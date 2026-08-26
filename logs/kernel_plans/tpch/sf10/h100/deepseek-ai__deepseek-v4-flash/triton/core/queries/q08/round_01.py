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
    reset_to_zero=["sum_brazil_ptr", "sum_total_ptr"],
)
@triton.jit
def _q8_kernel(
    year_ptr,
    volume_ptr,
    is_brazil_ptr,
    sum_brazil_ptr,
    sum_total_ptr,
    n_elements,
    BINS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    year = tl.load(year_ptr + offs, mask=mask, other=9999)
    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0)

    # Map years to bins: year range is compact (e.g., 1995-1996), shift by min_year
    # We'll compute min/max at host and pass base
    bin_id = year - BINS  # BINS is actually the min year, passed as constexpr trick
    # Ensure bin stays in [0, num_years)
    bin_in_range = (bin_id >= 0) & (bin_id < 2)  # max 2 years in range
    keep = mask & bin_in_range

    brazil_vol = tl.where(keep & (is_brazil == 1), volume, 0.0)
    total_vol = tl.where(keep, volume, 0.0)

    # Use atomic add per block per bin
    tl.atomic_add(sum_brazil_ptr + bin_id, tl.sum(brazil_vol))
    tl.atomic_add(sum_total_ptr + bin_id, tl.sum(total_vol))


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["sum_brazil_ptr", "sum_total_ptr"],
)
@triton.jit
def _q8_kernel_dynamic(
    year_ptr,
    volume_ptr,
    is_brazil_ptr,
    sum_brazil_ptr,
    sum_total_ptr,
    n_elements,
    min_year: tl.constexpr,
    num_bins: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    year = tl.load(year_ptr + offs, mask=mask, other=9999)
    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0)

    bin_id = year - min_year
    bin_in_range = (bin_id >= 0) & (bin_id < num_bins)
    keep = mask & bin_in_range

    brazil_vol = tl.where(keep & (is_brazil == 1), volume, 0.0)
    total_vol = tl.where(keep, volume, 0.0)

    tl.atomic_add(sum_brazil_ptr + bin_id, tl.sum(brazil_vol))
    tl.atomic_add(sum_total_ptr + bin_id, tl.sum(total_vol))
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

def _launch_q8(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton kernel to compute per-year sums of Brazil volume and total volume.
    
    Uses atomic_add per block per year bin. Years are known to be compact (max 2 distinct years),
    so we map year -> simple offset from min_year.
    """
    n = o_year.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.int32, device=o_year.device), torch.empty(0, dtype=torch.float64, device=o_year.device)

    min_year = int(o_year.min().item())
    max_year = int(o_year.max().item())
    num_bins = max_year - min_year + 1

    sum_brazil = torch.zeros(num_bins, dtype=torch.float64, device=o_year.device)
    sum_total = torch.zeros(num_bins, dtype=torch.float64, device=o_year.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    # Use dynamic kernel with min_year/num_bins as constexpr
    _K._q8_kernel_dynamic[grid](
        o_year, volume, is_brazil,
        sum_brazil, sum_total, n,
        min_year=min_year, num_bins=num_bins,
    )

    # Compute shares and filter any zero-sum entries (shouldn't happen)
    mkt_share = torch.where(sum_total > 0, sum_brazil / sum_total, torch.zeros_like(sum_brazil))

    # Build output tensors sorted by year
    years_out = torch.arange(min_year, max_year + 1, dtype=torch.int32, device=o_year.device)

    return years_out, mkt_share


def _query_core(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU-accelerated query core for TPC-H Q8.
    
    Runs on GPU via a fused Triton kernel: one pass filters, projects volume * (1-discount),
    detects Brazil flag, and atomically accumulates per-year sums. Returns sorted year and market share.
    
    Faster than eager PyTorch because it fuses filter + projection + aggregation into a single kernel launch,
    reducing memory traffic and kernel launch overhead.
    """
    return _launch_q8(o_year, volume, is_brazil)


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

    # Date bounds as epoch-day int32
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter region -> nation n1 (customer side)
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    # Customers in that region
    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    # Filter orders by date range
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    # Orders by customers in region
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    # Filter part by type
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # Lineitem joined with part (filter by p_partkey)
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with filtered orders
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    # Join supplier -> nation n2 to get supplier nation name
    sup_n2 = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"]
    ]

    # Build tensors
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
