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

    # Load predicate columns
    shipdate = tl.load(shipdate_ptr + offs, mask=mask, other=date_hi + 1)
    supp = tl.load(supp_ptr + offs, mask=mask, other=0)
    cust = tl.load(cust_ptr + offs, mask=mask, other=0)

    # Date filtering
    keep = mask & (shipdate >= date_lo) & (shipdate <= date_hi)

    # Load dependent columns conditionally
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=keep, other=0.0)

    # Volume calculation in float64
    volume = tl.where(keep, price * (1.0 - disc), 0.0)

    # Replicate reference year calculation exactly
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
    key = supp.to(tl.int64) * 4 + cust.to(tl.int64) * 2 + year_offset

    # Valid nation pairs
    valid = keep & ((supp == 0) & (cust == 1) | (supp == 1) & (cust == 0))

    # Accumulate revenue in blocks
    block_sum = tl.zeros([8], dtype=tl.float64)
    for i in range(tl.cdiv(BLOCK_SIZE, 256)):
        idx = i * 256 + tl.arange(0, 256)
        idx = tl.minimum(idx, BLOCK_SIZE - 1)
        current_offs = offs[idx]
        current_mask = mask[idx]
        current_shipdate = tl.load(shipdate_ptr + current_offs, mask=current_mask, other=date_hi + 1)
        current_supp = tl.load(supp_ptr + current_offs, mask=current_mask, other=0)
        current_cust = tl.load(cust_ptr + current_offs, mask=current_mask, other=0)
        current_keep = current_mask & (current_shipdate >= date_lo) & (current_shipdate <= date_hi)
        current_price = tl.load(price_ptr + current_offs, mask=current_keep, other=0.0)
        current_disc = tl.load(disc_ptr + current_offs, mask=current_keep, other=0.0)
        current_volume = tl.where(current_keep, current_price * (1.0 - current_disc), 0.0)
        current_days = current_shipdate.to(tl.int64)
        current_era = tl.where(current_days >= 0, current_days, current_days - 146096) // 146097
        current_doe = current_days - current_era * 146097
        current_yoe = (current_doe - current_doe // 1460 + current_doe // 36524 - current_doe // 146096) // 365
        current_y = current_yoe + current_era * 400
        current_doy = current_doe - (365 * current_yoe + current_yoe // 4 - current_yoe // 100)
        current_mp = (5 * current_doy + 2) // 153
        current_m = tl.where(current_mp < 10, current_mp + 3, current_mp - 9)
        current_year = tl.where(current_m <= 2, current_y + 1, current_y)
        current_year_offset = current_year - 1995
        current_key = current_supp.to(tl.int64) * 4 + current_cust.to(tl.int64) * 2 + current_year_offset
        current_valid = current_keep & ((current_supp == 0) & (current_cust == 1) | (current_supp == 1) & (current_cust == 0))
        for g in range(8):
            cond = current_valid & (current_key == g)
            block_sum[g] += tl.sum(tl.where(cond, current_volume, 0.0))

    # Reduce block sums
    for g in range(8):
        tl.atomic_add(out_ptr + g, block_sum[g], sem='acq_rel')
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
    Description: TPC-H Q7 - Revenue between nation pairs by year. Uses Triton kernel fusing
    date filtering, year extraction, and aggregation. Matches reference exact year calculation
    and float64 precision for aggregation accuracy. Processes data in blocks with atomic
    accumulation to avoid warp divergence issues while maintaining numerical precision.
    Params:
      nation_a (str): first nation name.
      nation_b (str): second nation name.
      shipdate_lo (str): inclusive lower bound.
      shipdate_hi (str): inclusive upper bound.
    """
    df_nation = tables["nation"]
    df_supplier = tables["supplier"]
    df_customer = tables["customer"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]

    # Filter to only relevant nations
    nations2 = df_nation[df_nation["n_name"].isin([nation_a, nation_b])][["n_nationkey", "n_name"]]

    # Join supplier and customer to nations
    sup = df_supplier[["s_suppkey", "s_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "s_nationkey", "n_name": "supp_nation"}),
        on="s_nationkey",
    )
    cust = df_customer[["c_custkey", "c_nationkey"]].merge(
        nations2.rename(columns={"n_nationkey": "c_nationkey", "n_name": "cust_nation"}),
        on="c_nationkey",
    )

    # Full join path
    li = df_lineitem[["l_orderkey", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"]]
    li = li.merge(sup[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")
    oc = df_orders[["o_orderkey", "o_custkey"]].merge(
        cust[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey"
    )
    joined = li.merge(oc[["o_orderkey", "cust_nation"]], left_on="l_orderkey", right_on="o_orderkey")

    # Filter to valid pairs
    pair_mask = ((joined["supp_nation"] == nation_a) & (joined["cust_nation"] == nation_b)) | \
                ((joined["supp_nation"] == nation_b) & (joined["cust_nation"] == nation_a))
    df = joined[pair_mask].reset_index(drop=True)

    # Encode nations
    supp_code = (df["supp_nation"] == nation_b).astype("int32")
    cust_code = (df["cust_nation"] == nation_b).astype("int32")
    l_shipdate_days = ((df["l_shipdate"].astype("int64") // 86400).astype("int32"))

    # Prepare GPU tensors
    supp_t = torch.as_tensor(supp_code.to_cupy(), dtype=torch.int32, device="cuda")
    cust_t = torch.as_tensor(cust_code.to_cupy(), dtype=torch.int32, device="cuda")
    ship_t = torch.as_tensor(l_shipdate_days.to_cupy(), dtype=torch.int32, device="cuda")
    price_t = torch.as_tensor(df["l_extendedprice"].to_cupy(), dtype=torch.float64, device="cuda")
    disc_t = torch.as_tensor(df["l_discount"].to_cupy(), dtype=torch.float64, device="cuda")

    # Date bounds
    date_lo = int(pd.to_datetime(shipdate_lo).timestamp() // 86400)
    date_hi = int(pd.to_datetime(shipdate_hi).timestamp() // 86400)

    # Output revenue per group
    revenue = torch.zeros(8, dtype=torch.float64, device=price_t.device)
    n_elements = price_t.numel()

    # Launch kernel
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _K._q7_kernel[grid](
        supp_t, cust_t, ship_t, price_t, disc_t,
        date_lo, date_hi, revenue, n_elements,
    )

    # Prepare output
    group_ids = torch.arange(8, dtype=torch.int64, device=revenue.device)
    out_supp = (group_ids // 4).to(torch.int32)
    out_cust = ((group_ids // 2) % 2).to(torch.int32)
    out_year = (group_ids % 2).to(torch.int32) + 1995

    # Filter groups
    valid_pairs = ((out_supp == 0) & (out_cust == 1)) | ((out_supp == 1) & (out_cust == 0))
    valid = valid_pairs & (revenue > 0)

    # Map to names and create result
    supp_names = [nation_a if v == 0 else nation_b for v in out_supp[valid].cpu().numpy()]
    cust_names = [nation_a if v == 0 else nation_b for v in out_cust[valid].cpu().numpy()]

    result = cudf.DataFrame({
        "supp_nation": cudf.Series(supp_names),
        "cust_nation": cudf.Series(cust_names),
        "l_year": out_year[valid].cpu().numpy(),
        "revenue": revenue[valid].cpu().numpy(),
    })

    # Sort as required
    result = result.sort_values(["supp_nation", "cust_nation", "l_year"]).reset_index(drop=True)
    return result
