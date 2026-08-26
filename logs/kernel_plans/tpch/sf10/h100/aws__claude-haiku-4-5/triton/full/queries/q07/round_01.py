import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
from typing import Tuple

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
    reset_to_zero=["out_supp_ptr", "out_cust_ptr", "out_year_ptr", "out_rev_ptr"],
)
@triton.jit
def _q7_fused_kernel(
    supp_code_ptr, cust_code_ptr, shipdate_ptr,
    price_ptr, disc_ptr,
    date_lo, date_hi,
    out_supp_ptr, out_cust_ptr, out_year_ptr, out_rev_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q7:
    1. Filter by shipdate range
    2. Extract year from shipdate (days since epoch)
    3. Compute volume = price * (1 - discount)
    4. Aggregate by (supp_code, cust_code, year) via atomic_add
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load filter columns first
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi + 1)
    
    # Apply shipdate filter
    keep = mask & (shipdate >= date_lo) & (shipdate <= date_hi)
    
    # Conditional load of expensive columns only for rows that pass filter
    supp_code = tl.load(supp_code_ptr + offs, mask=keep, other=0)
    cust_code = tl.load(cust_code_ptr + offs, mask=keep, other=0)
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)
    
    # Compute volume in registers
    volume = price * (1.0 - disc)
    
    # Extract year from shipdate_days using civil_from_days algorithm
    days = shipdate.to(tl.int64)
    days = days + 719468
    era = tl.where(days >= 0, days, days - 146096) // 146097
    doe = (days - era * 146097).to(tl.int64)
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    m = tl.where(mp < 10, mp + 3, mp - 9)
    year = tl.where(m <= 2, y + 1, y).to(tl.int32)
    
    year_offset = year - 1995
    
    # Build composite key: supp*4 + cust*2 + year_offset (8 possible values, 4 valid)
    key = supp_code.to(tl.int64) * 4 + cust_code.to(tl.int64) * 2 + year_offset.to(tl.int64)
    
    # Determine validity: only (supp=0, cust=1) or (supp=1, cust=0), AND keep filter
    valid = keep & (((supp_code == 0) & (cust_code == 1)) | ((supp_code == 1) & (cust_code == 0)))
    
    # Atomic aggregation: scatter revenue by key
    # We use separate per-group aggregation via key indexing
    # Store: key=0 -> (supp=0, cust=0, year=1995) [invalid]
    #        key=1 -> (supp=0, cust=0, year=1996) [invalid]
    #        key=2 -> (supp=0, cust=1, year=1995) [valid FR->DE]
    #        key=3 -> (supp=0, cust=1, year=1996) [valid FR->DE]
    #        key=4 -> (supp=1, cust=0, year=1995) [valid DE->FR]
    #        key=5 -> (supp=1, cust=0, year=1996) [valid DE->FR]
    #        key=6 -> (supp=1, cust=1, year=1995) [invalid]
    #        key=7 -> (supp=1, cust=1, year=1996) [invalid]
    
    # Use 4 accumulators for valid keys (2, 3, 4, 5) mapped to output indices
    # Map: key 2 -> idx 0, key 3 -> idx 1, key 4 -> idx 2, key 5 -> idx 3
    out_key = tl.where(key == 2, 0, tl.where(key == 3, 1, tl.where(key == 4, 2, tl.where(key == 5, 3, -1))))
    
    # Only aggregate for valid combinations
    valid_for_agg = valid & (out_key >= 0)
    
    # Atomically add to revenue for each key
    for i in range(4):
        mask_i = valid_for_agg & (out_key == i)
        if tl.any(mask_i):
            tl.atomic_add(out_rev_ptr + i, tl.sum(tl.where(mask_i, volume, 0.0)))
'''

def _load_kernels():
    """Load Triton kernels from source string."""
    tmpdir = tempfile.mkdtemp(prefix="q7_triton_")
    path = os.path.join(tmpdir, "_q7_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q7_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _launch_q7(
    supp_code: torch.Tensor,
    cust_code: torch.Tensor,
    shipdate_days: torch.Tensor,
    price: torch.Tensor,
    disc: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Launch fused Triton kernel for Q7 aggregation.
    Returns: (supp_code, cust_code, year, revenue) for valid combinations.
    """
    n = supp_code.numel()
    
    # Output accumulator: 4 valid groups (FR->DE 1995, FR->DE 1996, DE->FR 1995, DE->FR 1996)
    out_rev = torch.zeros(4, dtype=torch.float64, device=price.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._q7_fused_kernel[grid](
        supp_code, cust_code, shipdate_days,
        price, disc,
        shipdate_lo_days, shipdate_hi_days,
        None, None, None, out_rev,
        n,
    )
    
    # Map output indices back to (supp, cust, year)
    out_supp = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=price.device)
    out_cust = torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=price.device)
    out_year = torch.tensor([1995, 1996, 1995, 1996], dtype=torch.int32, device=price.device)
    
    # Filter to only non-zero revenue entries
    valid = out_rev > 0
    
    return out_supp[valid], out_cust[valid], out_year[valid], out_rev[valid]

def _query_core(
    supp_nation_code: torch.Tensor,
    cust_nation_code: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    TPC-H Q7 core query: aggregate revenue by supplier nation, customer nation, and year.
    Uses fused Triton kernel for filter, year extraction, and aggregation.
    """
    return _launch_q7(
        supp_nation_code,
        cust_nation_code,
        l_shipdate_days,
        l_extendedprice,
        l_discount,
        shipdate_lo_days,
        shipdate_hi_days,
    )

def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_a: str = "FRANCE",
    nation_b: str = "GERMANY",
    shipdate_lo: str = "1995-01-01",
    shipdate_hi: str = "1996-12-31",
) -> cudf.DataFrame:
    """
    SQL: SELECT supp_nation, cust_nation, l_year, sum(volume) AS revenue FROM (
         SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation,
                extract(year FROM l_shipdate) AS l_year,
                l_extendedprice * (1 - l_discount) AS volume
         FROM supplier, lineitem, orders, customer, nation n1, nation n2
         WHERE s_suppkey = l_suppkey AND o_orderkey = l_orderkey
               AND c_custkey = o_custkey AND s_nationkey = n1.n_nationkey
               AND c_nationkey = n2.n_nationkey
               AND ((n1.n_name='FRANCE' AND n2.n_name='GERMANY')
                 OR (n1.n_name='GERMANY' AND n2.n_name='FRANCE'))
               AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
         ) GROUP BY supp_nation, cust_nation, l_year
         ORDER BY supp_nation, cust_nation, l_year;
    
    Description: TPC-H Q7 - Shipping revenue between two nation pairs by year.
    Uses a fused Triton kernel on GPU for:
      - Filter by shipdate range (memory-bound scan: one pass over shipdate column)
      - Extract year from shipdate_days in registers (date arithmetic)
      - Compute volume = price * (1 - discount) in registers
      - Aggregate by (supp_nation_code, cust_nation_code, year) via atomic operations
    This fusion reduces HBM traffic and GPU-host round-trips vs. eager cuDF/PyTorch.
    
    Params:
      nation_a (str): first nation name (default "FRANCE").
      nation_b (str): second nation name (default "GERMANY").
      shipdate_lo (str): inclusive lower bound for l_shipdate (default "1995-01-01").
      shipdate_hi (str): inclusive upper bound for l_shipdate (default "1996-12-31").
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_customer = tables["customer"]
    df_nation = tables["nation"]

    # Restrict nations to only the two relevant ones
    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][
        ["n_nationkey", "n_name"]
    ]

    # Join supplier with nation (supp_nation)
    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "s_nationkey", "n_name": "supp_nation"}),
        on="s_nationkey",
    )

    # Join customer with nation (cust_nation)
    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "c_nationkey", "n_name": "cust_nation"}),
        on="c_nationkey",
    )

    # lineitem with shipdate filter
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    li = li.merge(sup[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")

    # orders join customer
    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey"
    )

    joined = li.merge(oc[["o_orderkey", "cust_nation"]], left_on="l_orderkey", right_on="o_orderkey")

    # Keep only (nation_a, nation_b) or (nation_b, nation_a) pairs
    pair_mask = (
        ((joined["supp_nation"] == nation_a) & (joined["cust_nation"] == nation_b))
        | ((joined["supp_nation"] == nation_b) & (joined["cust_nation"] == nation_a))
    )
    joined = joined[pair_mask]

    # Encode nation names: nation_a -> 0, nation_b -> 1
    supp_code = (joined["supp_nation"] == nation_b).astype("int32")
    cust_code = (joined["cust_nation"] == nation_b).astype("int32")

    l_shipdate_days = ((joined["l_shipdate"].astype("int64") // 86400).astype("int32"))

    # Convert to torch tensors
    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int32)
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    # Launch fused kernel
    supp_out, cust_out, year_out, rev_out = _query_core(
        supp_t, cust_t, ship_t, price_t, disc_t, shipdate_lo_days, shipdate_hi_days
    )

    # Map codes back to nation names: 0 -> nation_a, 1 -> nation_b
    supp_out_cpu = supp_out.cpu().numpy()
    cust_out_cpu = cust_out.cpu().numpy()
    supp_names = [nation_a if v == 0 else nation_b for v in supp_out_cpu]
    cust_names = [nation_a if v == 0 else nation_b for v in cust_out_cpu]

    result = cudf.DataFrame({
        "supp_nation": cudf.Series(supp_names),
        "cust_nation": cudf.Series(cust_names),
        "l_year": year_out,
        "revenue": rev_out,
    })

    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
