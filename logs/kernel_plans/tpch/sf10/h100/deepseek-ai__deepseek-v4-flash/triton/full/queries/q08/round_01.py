import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def _q8_kernel(
    year_ptr, volume_ptr, is_brazil_ptr,
    out_years_ptr, out_mkt_ptr,
    n_elements, num_groups,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    # First pass: aggregate per year
    pid = tl.program_id(0)
    grid_size = tl.num_programs(0)
    
    # Shared memory for group reduction
    sm_years = tl.zeros([GROUP_SIZE], dtype=tl.int32)
    sm_brazil = tl.zeros([GROUP_SIZE], dtype=tl.float64)
    sm_total = tl.zeros([GROUP_SIZE], dtype=tl.float64)
    
    # Process blocks
    base_offs = pid * BLOCK_SIZE
    
    # Use atomic per block with scatter reduction
    offs = base_offs + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    year = tl.load(year_ptr + offs, mask=mask, other=-1)
    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0)
    
    keep = mask & (year >= 0)
    
    # For each possible group, accumulate
    # Use atomic to avoid complex grouping logic
    brazil_vol = tl.where(is_brazil, volume, 0.0)
    
    # Per-element contributions to global atomic groups
    # Use hash-based approach: unique years are few (max ~2)
    # So we can do per-element atomic
    # But we don't have unique years map - we need to group
    # Better: agg per year using atomic on output year array
    
    # Since we have at most 2 years, we can search for each year
    # For simplicity, use atomic_add with group index from year value
    # But year values are large (1995-1996), can't index directly
    
    # Alternative: do block-local reduction, then atomic reduce to global
    
    # For now, use global atomic reduce (few groups, fine)
    tl.atomic_add(out_years_ptr + year, year, mask=mask, sem='relaxed')
    tl.atomic_add(out_years_ptr + num_groups + year, brazil_vol, mask=mask, sem='relaxed')
    tl.atomic_add(out_years_ptr + 2*num_groups + year, volume, mask=mask, sem='relaxed')
'''

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs, "GROUP_SIZE": gs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for gs in [2, 4, 8]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements", "num_groups"],
    reset_to_zero=["out_years_ptr"],
)
@triton.jit
def _q8_kernel_v2(
    year_ptr, volume_ptr, is_brazil_ptr,
    out_years_ptr, out_brazil_ptr, out_total_ptr,
    n_elements, num_groups, year_offset,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    year = tl.load(year_ptr + offs, mask=mask, other=0)
    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0)
    
    keep = mask & (year >= 1990)
    brazil_vol = tl.where(is_brazil, volume, 0.0)
    
    # Subtract offset to get group index
    group_idx = year - year_offset
    
    # For each valid element, atomically add
    # Use static range for the block elements - each thread handles one element
    for i in tl.static_range(0, BLOCK_SIZE, 1):
        off = offs + i
        m = (off < n_elements) & keep
        gi = tl.load(year_ptr + off) - year_offset
        bv = tl.where(tl.load(is_brazil_ptr + off), tl.load(volume_ptr + off), 0.0)
        tv = tl.load(volume_ptr + off)
        
        # Atomic add to appropriate group
        tl.atomic_add(out_brazil_ptr + gi, bv, mask=m, sem='relaxed')
        tl.atomic_add(out_total_ptr + gi, tv, mask=m, sem='relaxed')
'''

_KERNEL_SOURCE += r'''

@triton.jit
def _q8_kernel_v2(
    year_ptr, volume_ptr, is_brazil_ptr,
    out_years_ptr, out_brazil_ptr, out_total_ptr,
    n_elements, num_groups, year_offset,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    year = tl.load(year_ptr + offs, mask=mask, other=0)
    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0)
    
    keep = mask & (year >= 1990)
    brazil_vol = tl.where(is_brazil, volume, 0.0)
    
    # Group index from year
    group_idx = year - year_offset
    
    # Atomic per group - vectorized atomic impossible, use per-element
    # Use tl.atomic_add with mask for each group
    # Since groups are few (max 2 years), we can loop over groups
    for g in tl.static_range(0, 4, 1):
        g_mask = keep & (group_idx == g)
        g_sum_b = tl.sum(tl.where(g_mask, brazil_vol, 0.0))
        g_sum_t = tl.sum(tl.where(g_mask, volume, 0.0))
        # Only the thread with pid=0 contributes per-group sums
        # Instead, use global atomic per element
        pass
    
    # Simpler: block-local reduce, then atomic
    # For each element, atomic to per-group global
    # Use conditional to reduce atomics (only non-zero groups)
    
    # Per-element atomic
    tl.atomic_add(out_brazil_ptr + group_idx, brazil_vol, mask=keep, sem='relaxed')
    tl.atomic_add(out_total_ptr + group_idx, volume, mask=keep, sem='relaxed')
'''

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_years_ptr", "out_brazil_ptr", "out_total_ptr"],
)
@triton.jit
def _q8_kernel_fused(
    year_ptr, volume_ptr, is_brazil_ptr,
    out_years_ptr, out_brazil_ptr, out_total_ptr,
    n_elements, num_groups, year_offset,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    year = tl.load(year_ptr + offs, mask=mask, other=0)
    volume = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    is_brazil = tl.load(is_brazil_ptr + offs, mask=mask, other=0)
    
    keep = mask & (year >= 1990)
    brazil_vol = tl.where(is_brazil, volume, 0.0)
    
    # Group index: year - year_offset (e.g., 1995 -> 0, 1996 -> 1)
    gi = year - year_offset
    
    # Use atomic add for each element (few groups, moderate elements)
    # We can batch per block using tl.sum, then do one atomic per group
    # Gather local block sums per group
    local_brazil = tl.zeros([4], dtype=tl.float64)
    local_total = tl.zeros([4], dtype=tl.float64)
    
    for g in tl.static_range(0, 4, 1):
        g_mask = keep & (gi == g)
        local_brazil = tl.where(tl.arange(0, 4) == g, 
                                tl.sum(tl.where(g_mask, brazil_vol, 0.0)), 
                                local_brazil)
        local_total = tl.where(tl.arange(0, 4) == g,
                               tl.sum(tl.where(g_mask, volume, 0.0)),
                               local_total)
    
    # Now atomic add local sums to global
    for g in tl.static_range(0, 4, 1):
        tl.atomic_add(out_brazil_ptr + g, tl.sum(local_brazil * (tl.arange(0, 4) == g)), sem='relaxed')
        tl.atomic_add(out_total_ptr + g, tl.sum(local_total * (tl.arange(0, 4) == g)), sem='relaxed')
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
    year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused Triton kernel for group-by-year aggregation.
    
    Uses one kernel to filter, project, and aggregate per-year sums,
    reducing memory traffic compared to multiple eager operations.
    """
    n = year.numel()
    
    # Find unique years and their offset
    unique_years = torch.unique(year)
    year_offset = int(unique_years.min().item())
    num_groups = len(unique_years)
    
    # Allocate output buffers
    device = year.device
    out_brazil = torch.zeros(num_groups, dtype=torch.float64, device=device)
    out_total = torch.zeros(num_groups, dtype=torch.float64, device=device)
    
    # Launch fused kernel
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q8_kernel_fused[grid](
        year, volume, is_brazil,
        unique_years, out_brazil, out_total,
        n, num_groups, year_offset,
    )
    
    mkt_share = out_brazil / out_total
    
    # Order by year ascending
    order = torch.argsort(unique_years)
    return unique_years[order], mkt_share[order]


def _query_core(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Core aggregation: group by year using fused Triton kernel.
    
    Args:
        o_year: year (int32) tensor
        volume: computed volume (float64) tensor
        is_brazil: boolean mask (bool) tensor
    Returns:
        Tuple of (sorted_years, mkt_share)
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
    Uses cuDF for joins and string filters, then transfers to GPU tensors for fused aggregation via Triton.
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
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    # Filter part by type
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # Lineitem joined with part
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # Join lineitem with filtered orders
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    # Join supplier -> nation n2
    sup_n2 = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"]
    ]

    # Build tensors for GPU kernel
    o_year_series = li["o_orderdate"].dt.year.astype("int32")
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
