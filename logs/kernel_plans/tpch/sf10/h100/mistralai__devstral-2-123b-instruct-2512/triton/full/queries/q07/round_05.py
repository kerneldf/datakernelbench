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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q7_kernel(
    supp_ptr, cust_ptr, shipdate_ptr, price_ptr, disc_ptr,
    date_lo, date_hi, out_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load predicate columns (int32)
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi)
    supp = tl.load(supp_ptr + offs, mask=mask, other=0)
    cust = tl.load(cust_ptr + offs, mask=mask, other=0)

    # Keep predicate if within date
    keep = mask & (shipdate >= date_lo) & (shipdate <= date_hi)

    # Conditional load of price and discount
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)

    # Compute volume = l_extendedprice * (1 - l_discount)
    volume = tl.where(keep, price * (1.0 - disc), 0.0)

    # Compute group key: supp*4 + cust*2 + year_offset
    # Extract year from days using the civil_from_days algorithm
    days = shipdate.to(tl.int64)
    era = tl.where(days >= 0, days, days - 146096) // 146097
    doe = days - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    m = tl.where(mp < 10, mp + 3, mp - 9)
    year = tl.where(m <= 2, y + 1, y)
    year_offset = year - 1995
    key = supp.to(tl.int64) * 4 + cust.to(tl.int64) * 2 + year_offset.to(tl.int64)

    # Valid combos mask: FR->DE (supp=0,cust=1) or DE->FR (supp=1,cust=0)
    valid_supp_cust = ((supp == 0) & (cust == 1)) | ((supp == 1) & (cust == 0))
    valid = keep & valid_supp_cust

    # Prepare scratchpad in shared memory for the 8 groups
    group_acc = tl.zeros([8], dtype=tl.float64)

    # Loop over each of the 8 groups with scalar comparison
    for g in range(8):
        cond = valid & (key == g)
        # Compute sum for this group
        group_sum = tl.sum(tl.where(cond, volume, 0.0))
        # Accumulate via atomic add instead of __setitem__
        tl.atomic_add(out_ptr + g, group_sum)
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
    This implementation uses a single Triton kernel fusing the date filter, nation pair filtering, year extraction, volume projection, and aggregation over the 8 possible groups. Masked loads and scalar loops ensure compatibility with Triton's requirements while minimizing HBM traffic. The year extraction is vectorized via the civil_from_days algorithm. We only emit non-zero revenue groups and sort them as in the reference.
    Params:
      nation_a (str): first nation name.
      nation_b (str): second nation name.
      shipdate_lo (str): inclusive lower bound for l_shipdate.
      shipdate_hi (str): inclusive upper bound for l_shipdate.
    """
    df_nation = tables["nation"]
    df_supplier = tables["supplier"]
    df_customer = tables["customer"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]

    # Only join the two nation keys we care about
    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][["n_nationkey", "n_name"]]

    # Join supplier and customer to these two nations
    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "s_nationkey", "n_name": "supp_nation"}),
        on="s_nationkey",
    )
    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "c_nationkey", "n_name": "cust_nation"}),
        on="c_nationkey",
    )

    # lineitem joined with supplier's nation
    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    li = li.merge(sup[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")

    # orders joined with customer's nation
    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey"
    )

    # Full lineitem + supp_nation + cust_nation result
    joined = li.merge(oc[["o_orderkey", "cust_nation"]], left_on="l_orderkey", right_on="o_orderkey")

    # Restrict to (nation_a, nation_b) and (nation_b, nation_a) pairs
    pair_mask = (
        ((joined["supp_nation"] == nation_a) & (joined["cust_nation"] == nation_b))
        | ((joined["supp_nation"] == nation_b) & (joined["cust_nation"] == nation_a))
    )
    df = joined[pair_mask].reset_index(drop=True)

    # Encode nations: nation_a -> 0, nation_b -> 1
    supp_code = (df["supp_nation"] == nation_b).astype("int32")
    cust_code = (df["cust_nation"] == nation_b).astype("int32")
    l_shipdate_days = ((df["l_shipdate"].astype("int64") // 86400).astype("int32"))
    l_extendedprice = df["l_extendedprice"].astype("float64")
    l_discount = df["l_discount"].astype("float64")

    # Prepare torch tensors on GPU
    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int32, device="cuda")
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int32, device="cuda")
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32, device="cuda")
    price_t = torch.as_tensor(l_extendedprice.to_cupy(), dtype=torch.float64, device="cuda")
    disc_t = torch.as_tensor(l_discount.to_cupy(), dtype=torch.float64, device="cuda")

    # Convert date bounds to int32 days since epoch
    shipdate_lo_days = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    shipdate_hi_days = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Output array for 8 groups: revenue
    n_groups = 8
    revenue = torch.zeros(n_groups, dtype=torch.float64, device=price_t.device)
    n_elements = price_t.numel()

    # Launch kernel
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q7_kernel[grid](
        supp_t, cust_t, ship_t, price_t, disc_t,
        shipdate_lo_days, shipdate_hi_days, revenue, n_elements,
    )

    # Build output arrays for each possible group
    group_ids = torch.arange(n_groups, dtype=torch.int64, device=revenue.device)
    out_supp = (group_ids // 4).to(torch.int32)
    out_cust = ((group_ids // 2) % 2).to(torch.int32)
    out_year = (group_ids % 2).to(torch.int32) + 1995

    # Only keep valid combos: (supp=0,cust=1) or (supp=1,cust=0) and groups with revenue
    valid = ((out_supp == 0) & (out_cust == 1)) | ((out_supp == 1) & (out_cust == 0))
    valid = valid & (revenue > 0.0)

    # Map codes back to names
    supp_names = [nation_a if v == 0 else nation_b for v in out_supp[valid].cpu().numpy()]
    cust_names = [nation_a if v == 0 else nation_b for v in out_cust[valid].cpu().numpy()]

    result = cudf.DataFrame({
        "supp_nation": cudf.Series(supp_names),
        "cust_nation": cudf.Series(cust_names),
        "l_year": out_year[valid].cpu().numpy(),
        "revenue": revenue[valid].cpu().numpy(),
    })

    # Sort by columns as reference
    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
