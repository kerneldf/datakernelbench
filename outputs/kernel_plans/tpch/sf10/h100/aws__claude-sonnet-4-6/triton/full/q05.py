import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source — fused revenue accumulation per nation (small groups)
# After all joins are done in cuDF, we have nation_id (int32) and two fp64
# columns. The hot path is:  revenue_i = price_i * (1 - discount_i)
# then atomic-add into out[nation_id_i].
# With up to ~5 nations (ASIA region), num_nations is a compile-time constexpr.
# Memory-bound scan: one fused pass over price, discount, nation_id.
# ---------------------------------------------------------------------------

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
def _q5_revenue_kernel(
    price_ptr,
    discount_ptr,
    nation_id_ptr,
    out_ptr,
    n_elements,
    num_nations,          # scalar int  (≤ 25 for TPC-H)
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused single-pass scan:
      revenue_i = price_i * (1.0 - discount_i)
      out[nation_id_i] += revenue_i
    Uses tl.atomic_add per lane into a small out array (num_nations <= 25).
    Memory-bound: coalesced loads, minimal HBM traffic.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    price    = tl.load(price_ptr    + offs, mask=mask, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=mask, other=0.0)
    nid      = tl.load(nation_id_ptr + offs, mask=mask, other=0).to(tl.int64)

    revenue = price * (1.0 - discount)
    revenue = tl.where(mask, revenue, 0.0)

    # Scatter-add into small output array.
    # For each lane that is active, atomically add to out[nid].
    tl.atomic_add(out_ptr + nid, revenue, mask=mask)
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


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------

def _launch_q5(
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    nation_id: torch.Tensor,
    num_nations: int,
) -> torch.Tensor:
    """
    Launches the fused Triton kernel.
    Returns float64 tensor of shape (num_nations,) with per-nation revenue.
    Runs entirely on GPU HBM; single pass → memory-bound friendly.
    """
    n = l_extendedprice.numel()
    out = torch.zeros(num_nations, dtype=torch.float64, device=l_extendedprice.device)
    if n == 0:
        return out
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q5_revenue_kernel[grid](
        l_extendedprice,
        l_discount,
        nation_id,
        out,
        n,
        num_nations,
    )
    return out


# ---------------------------------------------------------------------------
# _query_core  (kept for modularity; called from run_query)
# ---------------------------------------------------------------------------

def _query_core(
    nation_id: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    num_nations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Hot path:
      - Triton fused kernel: single pass over (price, discount, nation_id)
        computes revenue per lane and atomically accumulates into out[nation_id].
      - Then argsort on the tiny out array (<=25 elements) on GPU.
    Much faster than reference eager path (no intermediate revenue tensor
    materialized to HBM before scatter_add, no separate mask step).
    """
    out = _launch_q5(l_extendedprice, l_discount, nation_id, num_nations)
    nation_ids_t = torch.arange(num_nations, dtype=torch.int64, device=out.device)
    order = torch.argsort(out, descending=True)
    return nation_ids_t[order], out[order]


# ---------------------------------------------------------------------------
# run_query
# ---------------------------------------------------------------------------

def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT n_name, sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM customer, orders, lineitem, supplier, nation, region
        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
          AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
          AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
          AND r_name = 'ASIA'
          AND o_orderdate >= DATE '1994-01-01'
          AND o_orderdate <  DATE '1995-01-01'
        GROUP BY n_name ORDER BY revenue DESC;

    Description:
        TPC-H Q5 — Local supplier volume for a region over one year.

        Pipeline split:
          cuDF: all joins, string filters, date filters, key propagation.
                These are join-heavy and string-keyed — cuDF is appropriate.
          Triton (GPU hot path): after joining, a single fused kernel scans
                the (price, discount, nation_id) columns in one pass and
                atomically accumulates per-nation revenue without materialising
                an intermediate revenue column. This is memory-bound; fusion
                removes one HBM write+read compared to the reference eager path.

    Params:
      tables        (dict): TPC-H tables as cudf.DataFrames.
      region_name   (str):  region to filter on  (default "ASIA").
      orderdate_lo  (str):  inclusive lower bound on order date (default "1994-01-01").
      orderdate_hi  (str):  exclusive upper bound on order date (default "1995-01-01").
    """
    df_customer  = tables["customer"]
    df_orders    = tables["orders"]
    df_lineitem  = tables["lineitem"]
    df_supplier  = tables["supplier"]
    df_nation    = tables["nation"]
    df_region    = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # ---- cuDF join/filter pipeline ----------------------------------------

    # 1. Filter region → nation (tiny tables)
    region_f = df_region[df_region["r_name"] == region_name][["r_regionkey"]]
    nation_f = df_nation.merge(region_f, left_on="n_regionkey", right_on="r_regionkey")[
        ["n_nationkey", "n_name"]
    ]

    # 2. Build compact nation_id mapping (at most 25 rows)
    nations_unique = (
        nation_f.drop_duplicates()
        .sort_values("n_nationkey")
        .reset_index(drop=True)
    )
    nations_unique["nation_id"] = cudf.Series(
        range(len(nations_unique)), dtype="int32"
    )
    num_nations = int(len(nations_unique))

    # 3. Filter orders by date using int32 epoch days
    odate_days = (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")
    date_mask = (odate_days >= lo_days) & (odate_days < hi_days)
    orders_f = df_orders[date_mask][["o_orderkey", "o_custkey"]]

    # 4. customer ⋈ orders  (on custkey)
    co = df_customer[["c_custkey", "c_nationkey"]].merge(
        orders_f, left_on="c_custkey", right_on="o_custkey"
    )[["c_nationkey", "o_orderkey"]]

    # 5. ⋈ lineitem  (on orderkey)
    col = co.merge(
        df_lineitem[["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]],
        left_on="o_orderkey", right_on="l_orderkey",
    )[["c_nationkey", "l_suppkey", "l_extendedprice", "l_discount"]]

    # 6. ⋈ supplier  (on suppkey) + filter c_nationkey == s_nationkey
    cols = col.merge(
        df_supplier[["s_suppkey", "s_nationkey"]],
        left_on="l_suppkey", right_on="s_suppkey",
    )
    cols = cols[cols["c_nationkey"] == cols["s_nationkey"]][
        ["s_nationkey", "l_extendedprice", "l_discount"]
    ]

    # 7. ⋈ filtered nation  (on nationkey) → get compact nation_id
    final_df = cols.merge(
        nations_unique[["n_nationkey", "nation_id"]],
        left_on="s_nationkey", right_on="n_nationkey",
    )[["nation_id", "l_extendedprice", "l_discount"]]

    # ---- Triton fused revenue kernel --------------------------------------
    nation_id_t = torch.as_tensor(
        final_df["nation_id"].astype("int32").to_cupy(), dtype=torch.int32
    )
    price_t = torch.as_tensor(
        final_df["l_extendedprice"].to_cupy(), dtype=torch.float64
    )
    discount_t = torch.as_tensor(
        final_df["l_discount"].to_cupy(), dtype=torch.float64
    )

    nation_ids_t, revenue_t = _query_core(
        nation_id_t, price_t, discount_t, num_nations
    )

    # ---- Assemble result ---------------------------------------------------
    result_ids = cudf.Series(nation_ids_t.to(torch.int64), dtype="int64")
    result_rev = cudf.Series(revenue_t, dtype="float64")
    result = cudf.DataFrame({"nation_id": result_ids, "revenue": result_rev})
    result = result.merge(
        nations_unique[["nation_id", "n_name"]].assign(
            nation_id=nations_unique["nation_id"].astype("int64")
        ),
        on="nation_id",
    )
    result = result.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cudf.DataFrame(
        {"n_name": result["n_name"], "revenue": result["revenue"]}
    )
