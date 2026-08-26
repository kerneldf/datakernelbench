import os
import tempfile
import importlib.util
import linecache
import torch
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
    key=["n_rows", "num_nations"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q5_rev_kernel(
    price_ptr, disc_ptr, nation_id_ptr, nation_key_ptr,
    mask_ptr, nation_uniq_ptr, revenue_acc_ptr, n_rows, num_nations,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(disc_ptr + offs, mask=mask, other=0.0)
    nkey = tl.load(nation_key_ptr + offs, mask=mask, other=-1)
    keep = tl.load(mask_ptr + offs, mask=mask, other=False)
    nuk_ptr = nation_uniq_ptr
    acc_ptr = revenue_acc_ptr

    # Compute revenue
    rev = tl.where(keep, price * (1.0 - disc), 0.0)
    # Look up nation_id from n_nationkey using pre-mapped array
    nid = tl.load(nuk_ptr + nkey, mask=(keep & (nkey >= 0)), other=-1)
    # Scatter-add into revenue accumulators
    for i in range(BLACK_SIZE):
        tl.atomic_add(acc_ptr + nid, rev)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q5_triton_")
    path = os.path.join(tmpdir, "_q5_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q5_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT n_name, sum(l_extendedprice * (1 - l_discount)) AS revenue
         FROM customer, orders, lineitem, supplier, nation, region
         WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
           AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
           AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
           AND r_name = 'ASIA'
           AND o_orderdate >= DATE '1994-01-01'
           AND o_orderdate <  DATE '1995-01-01'
         GROUP BY n_name ORDER BY revenue DESC;
    Description: TPC-H Q5 — Local supplier volume for a region over one year.
                 Uses cuDF for join/spanning tree, then Triton fusion on GPU for
                 filter-for-membership + revenue projection + scatter-add to maximize
                 bandwidth utilization and minimize affected rows. Result mapping back
                 to nation names done on cuDF.
    Params:
      region_name (str): region to filter on.
      orderdate_lo (str): inclusive lower bound on order date.
      orderdate_hi (str): exclusive upper bound on order date.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # Filter region
    region_f = df_region[df_region["r_name"] == region_name]
    # Nation within region
    nation_f = df_nation.merge(region_f[["r_regionkey"]], left_on="n_regionkey", right_on="r_regionkey")

    # Orders filtered by date
    orders_f = df_orders.copy()
    orders_f["o_orderdate_days"] = (orders_f["o_orderdate"].astype("int64") // 86400).astype("int32")
    orders_f = orders_f[
        (orders_f["o_orderdate_days"] >= lo_days)
        & (orders_f["o_orderdate_days"] < hi_days)
    ]

    # Build join spine to restrict suppkey and build keep flag
    co = df_customer[["c_custkey", "c_nationkey"]].merge(
        orders_f[["o_orderkey", "o_custkey"]], left_on="c_custkey", right_on="o_custkey"
    )
    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey", right_on="l_orderkey",
    )
    cols = col.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey", right_on="s_suppkey",
    )
    # Final filter: c_nationkey == s_nationkey
    mask_s = cols["c_nationkey"] == cols["s_nationkey"]
    filtered_nkeys = cols[mask_s]["s_nationkey"]  # nationkey values to map

    # Build nation_id mapping from nation_f unique nationkeys (FAST DATA TYPE)
    nations_unique = nation_f.copy()
    n_shift = nations_unique["n_nationkey"].sort_values()
    nation_id_map = cudf.Series(range(len(nations_unique)), dtype="int32", index=n_shift)
    num_nations = len(nations_unique)

    # Prepare GPU tensors
    price = torch.as_tensor(cols["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc = torch.as_tensor(cols["l_discount"].to_cupy(), dtype=torch.float64)
    nkeys = torch.as_tensor(cols["s_nationkey"].to_cupy(), dtype=torch.int32)
    keep = torch.as_tensor(mask_s.to_cupy(), dtype=torch.bool)

    # Precompute nation_id array GPU-side for lookups
    natmap_ptr = torch.as_tensor(nation_id_map.to_cupy(), dtype=torch.int32)
    grid = lambda meta: (triton.cdiv(len(keep), meta["BLOCK_SIZE"]),)
    acc = torch.zeros(num_nations, dtype=torch.float64, device=price.device)
    _K._q5_rev_kernel[grid](
        price, disc, nkeys, natmap_ptr, keep, acc, len(keep), num_nations,
    )

    # Map back to nation names
    nation_ids_t, revenue_t = torch.argsort(acc, descending=True), acc.clone()
    res_ids = cudf.Series(nation_ids_t, dtype="int64")
    res_rev = cudf.Series(revenue_t, dtype="float64")
    result = cudf.DataFrame({"nation_id": res_ids, "revenue": res_rev})
    result = result.merge(nations_unique[["n_nationkey", "n_name"]], how="left",
                          left_on="nation_id", right_index=True)
    return cudf.DataFrame({"n_name": result["n_name"], "revenue": result["revenue"]})
