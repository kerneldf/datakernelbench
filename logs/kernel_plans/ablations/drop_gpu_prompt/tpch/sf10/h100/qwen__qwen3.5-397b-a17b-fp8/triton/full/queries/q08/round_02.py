import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

# Triton kernels must be loaded from a separate file to satisfy JIT requirements.
# We embed the source in a string and write it at import time.
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_total_ptr", "out_brazil_ptr"],
)
@triton.jit
def _q8_kernel(
    years_ptr,
    vol_ptr,
    brazil_ptr,
    out_total_ptr,
    out_brazil_ptr,
    min_year,
    num_groups,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Maximum number of groups supported by this kernel (must be power of 2 for arange)
    MAX_GROUPS: tl.constexpr = 32
    
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load data
    year_vals = tl.load(years_ptr + offs, mask=mask, other=0)
    vol_vals = tl.load(vol_ptr + offs, mask=mask, other=0.0)
    brazil_vals = tl.load(brazil_ptr + offs, mask=mask, other=0.0)
    
    # Compute group indices relative to min_year
    idx_vals = year_vals - min_year
    
    # Prepare group offsets for accumulation (power of 2 required)
    group_offs = tl.arange(0, MAX_GROUPS)
    
    # Broadcast to (BLOCK_SIZE, MAX_GROUPS) for matching
    # idx_col: (BLOCK_SIZE, 1)
    # group_row: (1, MAX_GROUPS)
    idx_col = idx_vals[:, None]
    group_row = group_offs[None, :]
    
    # Match mask: (BLOCK_SIZE, MAX_GROUPS)
    # True where row's year index matches column's group offset
    match = (idx_col == group_row) & (mask[:, None])
    
    # Expand values for broadcasting
    vol_col = vol_vals[:, None]
    brazil_col = brazil_vals[:, None]
    
    # Accumulate sums per group for this block
    # tl.sum over axis=0 (BLOCK_SIZE dimension)
    sum_total_block = tl.sum(tl.where(match, vol_col, 0.0), axis=0)
    sum_brazil_block = tl.sum(tl.where(match, vol_col * brazil_col, 0.0), axis=0)
    
    # Write block accumulators to global memory via atomic_add
    # Loop over MAX_GROUPS (unrolled at compile time)
    for i in tl.static_range(MAX_GROUPS):
        if i < num_groups:
            tl.atomic_add(out_total_ptr + i, sum_total_block[i])
            tl.atomic_add(out_brazil_ptr + i, sum_brazil_block[i])
'''

def _load_kernels():
    """Writes Triton kernel source to a temp file and imports it."""
    tmpdir = tempfile.mkdtemp(prefix="q8_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load kernels at module import
_K = _load_kernels()

def _query_core(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Aggregates volume and brazil_volume by year using a fused Triton kernel.
    Falls back to PyTorch if group count exceeds kernel capacity (safety).
    """
    n = o_year.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.int32, device=o_year.device), \
               torch.empty(0, dtype=torch.float64, device=o_year.device)
    
    # Determine group range
    min_year = int(o_year.min().item())
    max_year = int(o_year.max().item())
    num_groups = max_year - min_year + 1
    
    # Fallback if groups exceed kernel capacity (should not happen for Q8 defaults)
    if num_groups > 32:
        unique_years, inv = torch.unique(o_year, return_inverse=True)
        num_groups_fallback = unique_years.shape[0]
        brazil_volume = torch.where(is_brazil, volume, torch.zeros_like(volume))
        sum_brazil = torch.zeros(num_groups_fallback, dtype=torch.float64, device=volume.device)
        sum_total = torch.zeros(num_groups_fallback, dtype=torch.float64, device=volume.device)
        sum_brazil.scatter_add_(0, inv, brazil_volume)
        sum_total.scatter_add_(0, inv, volume)
        mkt_share = sum_brazil / sum_total
        order = torch.argsort(unique_years)
        return unique_years[order], mkt_share[order]
    
    # Prepare output buffers
    out_total = torch.zeros(num_groups, dtype=torch.float64, device=volume.device)
    out_brazil = torch.zeros(num_groups, dtype=torch.float64, device=volume.device)
    
    # Launch kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q8_kernel[grid](
        o_year,
        volume,
        is_brazil,
        out_total,
        out_brazil,
        min_year,
        num_groups,
        n,
    )
    
    # Filter out groups with zero volume (no data)
    # and compute market share
    valid = out_total > 0
    if not valid.any():
        return torch.empty(0, dtype=torch.int32, device=o_year.device), \
               torch.empty(0, dtype=torch.float64, device=o_year.device)
    
    years = torch.arange(min_year, min_year + num_groups, dtype=torch.int32, device=o_year.device)
    years = years[valid]
    mkt_share = (out_brazil[valid] / out_total[valid])
    
    # Sort by year (already sorted since we used arange, but ensure consistency)
    order = torch.argsort(years)
    return years[order], mkt_share[order]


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
                 Uses cuDF for relational joins and filters (string/key heavy).
                 Uses Triton for fused numeric aggregation (filter, project, group-by sum) to reduce HBM traffic.
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables.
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

    # Build tensors for Triton kernel
    # o_year: int32
    o_year_series = (li["o_orderdate"].dt.year).astype("int32")
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)
    
    # volume: float64
    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t = price_t * (1.0 - disc_t)

    # is_brazil: float64 (0.0 or 1.0) for easier math in kernel
    is_brazil_t = torch.as_tensor(
        (li["n_name"] == nation_name).astype("float64").to_cupy()
    )

    years_t, mkt_share_t = _query_core(o_year_t, volume_t, is_brazil_t)

    return cudf.DataFrame({
        "o_year": years_t,
        "mkt_share": mkt_share_t,
    })
