import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd

# ----------------------------------------------------------------------
# Triton kernel source (written to a temp file at import time)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
    reset_to_zero=["sum_brazil_ptr", "sum_total_ptr"],
)
@triton.jit
def _agg_kernel(
    year_ptr,            # int32 *
    volume_ptr,          # float64 *
    brazil_ptr,          # int8 *
    year_base,           # int32 scalar
    sum_brazil_ptr,      # float64 *
    sum_total_ptr,       # float64 *
    n_elements,          # int64 scalar
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load columns (masked)
    year = tl.load(year_ptr + offs, mask=mask, other=0)
    vol = tl.load(volume_ptr + offs, mask=mask, other=0.0)
    brazil = tl.load(brazil_ptr + offs, mask=mask, other=0)

    # Compute year bucket (0‑based)
    idx = year - year_base

    # Global aggregates per year (atomic adds)
    ptr_total = sum_total_ptr + idx
    tl.atomic_add(ptr_total, vol)

    add_brazil = tl.where(brazil != 0, vol, 0.0)
    ptr_brazil = sum_brazil_ptr + idx
    tl.atomic_add(ptr_brazil, add_brazil)
'''

def _load_kernels():
    """Write the kernel source to a temporary file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="tpch_q8_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()   # exposes _K._agg_kernel

# ----------------------------------------------------------------------
# Helper / launch functions
# ----------------------------------------------------------------------
def _launch_agg(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fuse the group‑by aggregation for Q8 into a single Triton kernel.

    Parameters
    ----------
    o_year : torch.Tensor[int32]
        Year extracted from order date.
    volume : torch.Tensor[float64]
        l_extendedprice * (1 - l_discount).
    is_brazil : torch.Tensor[int8] (0/1)
        Boolean mask of supplier nation = 'BRAZIL'.

    Returns
    -------
    (sum_brazil_per_year, sum_total_per_year) as torch tensors (float64)
    """
    device = o_year.device
    n_elements = o_year.numel()

    # Determine contiguous year range
    year_min = int(o_year.min().item())
    year_max = int(o_year.max().item())
    n_years = year_max - year_min + 1

    # Allocate per‑year accumulators
    sum_total = torch.zeros(n_years, dtype=torch.float64, device=device)
    sum_brazil = torch.zeros(n_years, dtype=torch.float64, device=device)

    # Triton launch
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._agg_kernel[grid](
        o_year,
        volume,
        is_brazil,
        year_min,
        sum_brazil,
        sum_total,
        n_elements,
    )
    return sum_brazil, sum_total

def _query_core(
    o_year: torch.Tensor,
    volume: torch.Tensor,
    is_brazil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core computation for TPC‑H Q8.

    Returns
    -------
    years : torch.Tensor[int32]  (sorted ascending)
    mkt_share : torch.Tensor[float64]  (same order as years)
    """
    # Run the fused aggregation kernel
    sum_brazil, sum_total = _launch_agg(o_year, volume, is_brazil)

    # Compute market share per year
    mkt_share = sum_brazil / sum_total

    # Recover year values (sorted)
    year_min = int(o_year.min().item())
    years = torch.arange(year_min, year_min + sum_total.shape[0], dtype=torch.int32, device=o_year.device)

    # Already in ascending order; remove any year with zero total (should not happen)
    valid = sum_total != 0
    return years[valid], mkt_share[valid]

# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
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
               sum(CASE WHEN nation = 'BRAZIL' THEN volume ELSE 0 END) /
               sum(volume) AS mkt_share
        FROM (
            SELECT extract(year FROM o_orderdate) AS o_year,
                   l_extendedprice * (1 - l_discount) AS volume,
                   n2.n_name AS nation
            FROM   part, supplier, lineitem, orders, customer,
                   nation n1, nation n2, region
            WHERE  p_partkey = l_partkey
               AND s_suppkey = l_suppkey
               AND l_orderkey = o_orderkey
               AND o_custkey = c_custkey
               AND c_nationkey = n1.n_nationkey
               AND n1.n_regionkey = r_regionkey
               AND r_name = :region_name
               AND s_nationkey = n2.n_nationkey
               AND o_orderdate BETWEEN :orderdate_lo AND :orderdate_hi
               AND p_type = :part_type) AS all_nations
        GROUP BY o_year
        ORDER BY o_year;

    Description:
        All joins are performed with cuDF (GPU‑accelerated) because they involve
        string columns and key look‑ups.  The expensive scan over the final
        fact table (lineitem + filtered dimensions) is fused into a single
        Triton kernel that:
            * loads year, volume, and a boolean Brazil‑mask,
            * computes per‑year aggregates with `tl.atomic_add`,
            * runs in a single pass over memory (≈1 × table size).
        This eliminates the multiple Torch passes (`unique`, `scatter_add`,
        etc.) from the reference implementation and reduces HBM traffic,
        yielding a noticeable speed‑up on H100.

    Params
    ------
    tables : dict[str, cudf.DataFrame]
        Mapping of table name to pre‑loaded cuDF DataFrames.
    region_name, part_type, nation_name, orderdate_lo, orderdate_hi : str
        Query parameters (same defaults as the reference).

    Returns
    -------
    cudf.DataFrame
        Columns ``o_year`` (int32) and ``mkt_share`` (float64) sorted by year.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Prepare filtered dimension tables using cuDF
    # ------------------------------------------------------------------
    df_part = tables["part"]
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    # Convert date bounds once (int32 epoch‑days)
    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Region → nation (customer side)
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    n1 = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey"]
    ].rename(columns={"n_nationkey": "n1_nationkey"})

    # Customers in the chosen region
    cust_r = df_customer.merge(n1, left_on="c_nationkey", right_on="n1_nationkey")[
        ["c_custkey"]
    ]

    # Orders within date range
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = df_orders[(o_days >= lo_days) & (o_days <= hi_days)][
        ["o_orderkey", "o_custkey", "o_orderdate"]
    ]
    # Keep only orders from customers in the region
    orders_f = orders_f.merge(cust_r, left_on="o_custkey", right_on="c_custkey")[
        ["o_orderkey", "o_orderdate"]
    ]

    # Part filter
    part_f = df_part[df_part["p_type"] == part_type][["p_partkey"]]

    # lineitem + part
    li = df_lineitem.merge(part_f, left_on="l_partkey", right_on="p_partkey")[
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    ]

    # lineitem + orders
    li = li.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")[
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"]
    ]

    # supplier → nation (supplier side)
    sup_n2 = df_supplier.merge(
        df_nation, left_on="s_nationkey", right_on="n_nationkey"
    )[["s_suppkey", "n_name"]]

    li = li.merge(sup_n2, left_on="l_suppkey", right_on="s_suppkey")[
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"]
    ]

    # ------------------------------------------------------------------
    # 2️⃣  Materialize columns as Torch tensors (GPU resident)
    # ------------------------------------------------------------------
    o_year_series = (li["o_orderdate"].dt.year).astype("int32")
    o_year_t = torch.as_tensor(o_year_series.to_cupy(), dtype=torch.int32)

    price_t = torch.as_tensor(li["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(li["l_discount"].to_cupy(), dtype=torch.float64)
    volume_t = price_t * (1.0 - disc_t)

    # Boolean mask for Brazil (use int8 for Triton friendliness)
    is_brazil_t = torch.as_tensor(
        (li["n_name"] == nation_name).astype("int8").to_cupy(),
        dtype=torch.int8,
    )

    # ------------------------------------------------------------------
    # 3️⃣  Run the fused aggregation
    # ------------------------------------------------------------------
    years_t, mkt_share_t = _query_core(o_year_t, volume_t, is_brazil_t)

    return cudf.DataFrame({
        "o_year": years_t,
        "mkt_share": mkt_share_t,
    })
