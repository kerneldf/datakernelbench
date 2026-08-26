"""
TPC-H Q5 — Triton-fused aggregation over a region's local supplier volume.

Strategy
--------
* cuDF handles the heavy joins (customer⋈orders⋈lineitem⋈supplier⋈nation⋈region)
  because they are key-based hash joins on int64 columns — cuDF is excellent here.
* The final hot path (project l_extendedprice * (1 - l_discount), scatter-add per
  nation_id) is memory-bound: a single fused Triton kernel does the projection
  and grouped atomic add in one pass over the joined columns. This avoids the
  PyTorch temporaries (`revenue = price * (1 - disc)`, `scatter_add_`) and
  replaces them with one HBM scan + 25-way atomic_add into a tiny accumulator.
* Final ordering / name lookup is done in cuDF on the 25-row result.
"""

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
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q5_group_sum_kernel(
    nation_id_ptr,   # int64
    price_ptr,       # float64
    discount_ptr,    # float64
    out_ptr,         # float64 [num_nations]
    n_elements,
    num_nations,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    nid = tl.load(nation_id_ptr + offs, mask=mask, other=0)
    price = tl.load(price_ptr + offs, mask=mask, other=0.0)
    disc = tl.load(discount_ptr + offs, mask=mask, other=0.0)

    rev = price * (1.0 - disc)
    rev = tl.where(mask, rev, 0.0)

    # 25 nations is small; do a static loop and atomic_add per group.
    for g in tl.static_range(0, 25):
        sel = nid == g
        partial = tl.sum(tl.where(sel & mask, rev, 0.0))
        tl.atomic_add(out_ptr + g, partial)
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


def _launch_group_sum(
    nation_id: torch.Tensor,
    price: torch.Tensor,
    discount: torch.Tensor,
    num_nations: int,
) -> torch.Tensor:
    """Fused project + grouped sum on GPU. Returns fp64[num_nations]."""
    n = nation_id.numel()
    out = torch.zeros(num_nations, dtype=torch.float64, device=price.device)
    if n == 0:
        return out
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q5_group_sum_kernel[grid](
        nation_id, price, discount, out, n, num_nations,
    )
    return out


def run_query(
    tables: dict,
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
           AND r_name = :region_name
           AND o_orderdate >= :orderdate_lo
           AND o_orderdate <  :orderdate_hi
         GROUP BY n_name ORDER BY revenue DESC;

    Description: TPC-H Q5. cuDF performs the multi-way joins; a single fused
    Triton kernel performs the project (l_extendedprice * (1 - l_discount))
    and the per-nation grouped sum in one HBM pass. Result columns are then
    sorted in cuDF over the small (≤25-row) output.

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

    # --- small dim filters in cuDF --------------------------------------------------
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    nation_f = df_nation.merge(
        region_f, left_on="n_regionkey", right_on="r_regionkey"
    )[["n_nationkey", "n_name"]]

    # Build dense nation_id mapping (sorted by n_nationkey)
    nations_unique = (
        nation_f.drop_duplicates()
        .sort_values("n_nationkey")
        .reset_index(drop=True)
    )
    num_nations = int(len(nations_unique))
    nations_unique["nation_id"] = cudf.Series(
        range(num_nations), dtype="int64"
    )

    if num_nations == 0:
        return cudf.DataFrame({
            "n_name": cudf.Series([], dtype="object"),
            "revenue": cudf.Series([], dtype="float64"),
        })

    # --- orders date filter ---------------------------------------------------------
    o_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    omask = (o_days >= lo_days) & (o_days < hi_days)
    orders_f = df_orders[omask][["o_orderkey", "o_custkey"]]

    # --- joins (cuDF) ---------------------------------------------------------------
    co = df_customer[["c_custkey", "c_nationkey"]].merge(
        orders_f, left_on="c_custkey", right_on="o_custkey"
    )

    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey",
        right_on="l_orderkey",
    )

    cols = col.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey",
        right_on="s_suppkey",
    )
    cols = cols[cols["c_nationkey"] == cols["s_nationkey"]]

    final_df = cols.merge(
        nations_unique[["n_nationkey", "nation_id"]],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )

    # --- fused Triton hot path ------------------------------------------------------
    nation_id_t = torch.as_tensor(
        final_df["nation_id"].to_cupy(), dtype=torch.int64
    )
    price_t = torch.as_tensor(
        final_df["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    discount_t = torch.as_tensor(
        final_df["l_discount"].to_cupy(), dtype=torch.float64
    )

    revenue_per_nation = _launch_group_sum(
        nation_id_t, price_t, discount_t, num_nations
    )

    # --- assemble result in cuDF (tiny: <=25 rows) ----------------------------------
    rev_series = cudf.Series(revenue_per_nation, dtype="float64")
    nid_series = cudf.Series(
        torch.arange(num_nations, dtype=torch.int64, device=price_t.device),
        dtype="int64",
    )
    result = cudf.DataFrame({"nation_id": nid_series, "revenue": rev_series})
    result = result.merge(
        nations_unique[["nation_id", "n_name"]], on="nation_id"
    )
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cudf.DataFrame({
        "n_name": result["n_name"],
        "revenue": result["revenue"],
    })
