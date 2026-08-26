import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton
import triton.language as tl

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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q7_kernel(
    supp_ptr, cust_ptr, ship_ptr, price_ptr, disc_ptr,
    date_lo, date_hi, base_year,
    out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load data
    supp = tl.load(supp_ptr + offs, mask=mask, other=0)
    cust = tl.load(cust_ptr + offs, mask=mask, other=0)
    ship = tl.load(ship_ptr + offs, mask=mask, other=date_hi)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)

    # Filter by date
    valid_date = (ship >= date_lo) & (ship <= date_hi)
    
    # Filter by nation pair (supp != cust)
    # supp, cust are 0 or 1. Valid pairs are (0,1) and (1,0).
    valid_nation = supp != cust

    keep = valid_date & valid_nation & mask

    # Compute volume
    volume = price * (1.0 - disc)

    # Compute year from shipdate (days since epoch)
    # Using Howard Hinnant's civil_from_days algorithm adapted for Triton
    # days is int32, but we promote to int64 for safety in arithmetic
    days = ship.to(tl.int64)
    days = days + 719468
    era = tl.where(days >= 0, days, days - 146096) // 146097
    doe = (days - era * 146097).to(tl.int64)
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    m = tl.where(mp < 10, mp + 3, mp - 9)
    year = tl.where(m <= 2, y + 1, y).to(tl.int32)

    # Compute year offset relative to base_year
    year_offset = (year - base_year).to(tl.int32)

    # Compute group key: supp*4 + cust*2 + year_offset
    # supp, cust in {0, 1}, year_offset in {0, 1} for 2-year range
    key = supp.to(tl.int32) * 4 + cust.to(tl.int32) * 2 + year_offset

    # Accumulate into 8 bins in registers
    # We unroll the loop over 8 groups
    acc0 = tl.zeros([1], dtype=tl.float64)
    acc1 = tl.zeros([1], dtype=tl.float64)
    acc2 = tl.zeros([1], dtype=tl.float64)
    acc3 = tl.zeros([1], dtype=tl.float64)
    acc4 = tl.zeros([1], dtype=tl.float64)
    acc5 = tl.zeros([1], dtype=tl.float64)
    acc6 = tl.zeros([1], dtype=tl.float64)
    acc7 = tl.zeros([1], dtype=tl.float64)

    # Mask for each group
    # key is vector, we compare to scalar
    k0 = (key == 0) & keep
    k1 = (key == 1) & keep
    k2 = (key == 2) & keep
    k3 = (key == 3) & keep
    k4 = (key == 4) & keep
    k5 = (key == 5) & keep
    k6 = (key == 6) & keep
    k7 = (key == 7) & keep

    # Sum volumes for each group
    v0 = tl.sum(tl.where(k0, volume, 0.0))
    v1 = tl.sum(tl.where(k1, volume, 0.0))
    v2 = tl.sum(tl.where(k2, volume, 0.0))
    v3 = tl.sum(tl.where(k3, volume, 0.0))
    v4 = tl.sum(tl.where(k4, volume, 0.0))
    v5 = tl.sum(tl.where(k5, volume, 0.0))
    v6 = tl.sum(tl.where(k6, volume, 0.0))
    v7 = tl.sum(tl.where(k7, volume, 0.0))

    # Atomic add to global output
    # Only if sum > 0 to reduce contention
    tl.atomic_add(out_ptr, v0)
    tl.atomic_add(out_ptr + 1, v1)
    tl.atomic_add(out_ptr + 2, v2)
    tl.atomic_add(out_ptr + 3, v3)
    tl.atomic_add(out_ptr + 4, v4)
    tl.atomic_add(out_ptr + 5, v5)
    tl.atomic_add(out_ptr + 6, v6)
    tl.atomic_add(out_ptr + 7, v7)
'''

def _load_kernels():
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

def _query_core(
    supp_nation_code: torch.Tensor,
    cust_nation_code: torch.Tensor,
    l_shipdate_days: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    shipdate_lo_days: int,
    shipdate_hi_days: int,
    base_year: int,
) -> torch.Tensor:
    n = l_extendedprice.numel()
    out = torch.zeros(8, dtype=torch.float64, device=l_extendedprice.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q7_kernel[grid](
        supp_nation_code, cust_nation_code, l_shipdate_days,
        l_extendedprice, l_discount,
        shipdate_lo_days, shipdate_hi_days, base_year,
        out, n,
    )
    return out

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
                 Uses Triton fused kernel for filter, project, and aggregate.
                 cuDF handles joins and string filtering; Triton handles numeric heavy lifting.
    Params:
      nation_a (str): first nation name.
      nation_b (str): second nation name.
      shipdate_lo (str): inclusive lower bound for l_shipdate.
      shipdate_hi (str): inclusive upper bound for l_shipdate.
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

    # Keep only (FRANCE,GERMANY) or (GERMANY,FRANCE) pairs
    pair_mask = (
        ((joined["supp_nation"] == nation_a) & (joined["cust_nation"] == nation_b))
        | ((joined["supp_nation"] == nation_b) & (joined["cust_nation"] == nation_a))
    )
    joined = joined[pair_mask]

    # Encode nation names: nation_a -> 0, nation_b -> 1
    supp_code = (joined["supp_nation"] == nation_b).astype("int32")
    cust_code = (joined["cust_nation"] == nation_b).astype("int32")

    l_shipdate_days = ((joined["l_shipdate"].astype("int64") // 86400).astype("int32"))

    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int32)
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int32)
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)

    # Compute base_year for kernel
    base_year = int(pd.to_datetime(shipdate_lo).year)

    rev_out = _query_core(
        supp_t, cust_t, ship_t, price_t, disc_t,
        shipdate_lo_days, shipdate_hi_days, base_year
    )

    # Build output arrays for each possible group
    group_ids = torch.arange(8, dtype=torch.int64, device=rev_out.device)
    out_supp = (group_ids // 4).to(torch.int32)
    out_cust = ((group_ids // 2) % 2).to(torch.int32)
    out_year = (group_ids % 2).to(torch.int32) + base_year

    # Only keep valid combos: (supp=0,cust=1) or (supp=1,cust=0)
    valid = ((out_supp == 0) & (out_cust == 1)) | ((out_supp == 1) & (out_cust == 0))
    # Also only include groups that actually have data
    valid = valid & (rev_out > 0)

    out_supp_valid = out_supp[valid]
    out_cust_valid = out_cust[valid]
    out_year_valid = out_year[valid]
    rev_out_valid = rev_out[valid]

    # Map codes back to names: 0 -> nation_a, 1 -> nation_b
    supp_out_cpu = out_supp_valid.cpu().numpy()
    cust_out_cpu = out_cust_valid.cpu().numpy()
    supp_names = [nation_a if v == 0 else nation_b for v in supp_out_cpu]
    cust_names = [nation_a if v == 0 else nation_b for v in cust_out_cpu]

    result = cudf.DataFrame({
        "supp_nation": cudf.Series(supp_names),
        "cust_nation": cudf.Series(cust_names),
        "l_year": out_year_valid.cpu().numpy(),
        "revenue": rev_out_valid.cpu().numpy(),
    })

    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
