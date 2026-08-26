import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import cupy as cp
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Triton kernel source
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
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _q21_kernel(
    orderkey_ptr,
    suppid_ptr,
    late_ptr,
    lo_orderkeys_ptr,
    lo_distinct_ptr,
    lo_late_dist_ptr,
    counts_ptr,
    n_elements,
    lo_n,
    num_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    suppid   = tl.load(suppid_ptr   + offs, mask=mask, other=-1)
    late     = tl.load(late_ptr     + offs, mask=mask, other=0)
    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=-1)

    keep = mask & (suppid >= 0) & (late == 1)

    # Binary search for orderkey in sorted lo_orderkeys (26 iters covers 67M)
    lo_idx = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi_idx = tl.full([BLOCK_SIZE], lo_n, dtype=tl.int64)

    for _ in tl.static_range(26):
        mid     = (lo_idx + hi_idx) >> 1
        mid_val = tl.load(lo_orderkeys_ptr + mid, mask=keep, other=0)
        go_r    = mid_val < orderkey
        lo_idx  = tl.where(keep & go_r,  mid + 1, lo_idx)
        hi_idx  = tl.where(keep & ~go_r, mid,     hi_idx)

    idx       = lo_idx
    distinct  = tl.load(lo_distinct_ptr  + idx, mask=keep, other=0)
    late_dist = tl.load(lo_late_dist_ptr + idx, mask=keep, other=0)

    exists_other  = distinct  >= 2
    no_other_late = late_dist <= 1

    keep = keep & exists_other & no_other_late

    sid = suppid.to(tl.int64)
    tl.atomic_add(counts_ptr + sid,
                  tl.where(keep, 1, 0).to(tl.int64),
                  mask=keep)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q21_triton_")
    path   = os.path.join(tmpdir, "_q21_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q21_kernels", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------
def _launch_q21(
    orderkey_t: torch.Tensor,
    suppid_t: torch.Tensor,
    late_t: torch.Tensor,
    lo_orderkeys_t: torch.Tensor,
    lo_distinct_t: torch.Tensor,
    lo_late_dist_t: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    n    = orderkey_t.numel()
    lo_n = lo_orderkeys_t.numel()
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=orderkey_t.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q21_kernel[grid](
        orderkey_t, suppid_t, late_t,
        lo_orderkeys_t, lo_distinct_t, lo_late_dist_t,
        counts, n, lo_n, num_suppliers,
    )
    return counts


# ---------------------------------------------------------------------------
# run_query
# ---------------------------------------------------------------------------
def run_query(
    tables: dict,
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 – Suppliers Who Kept Orders Waiting.

    Description:
      cuDF performs joins/string filters on small dimension tables.
      Per-orderkey aggregations (distinct-supplier counts) are done in cuDF
      using hash-based groupby — fast on GPU for moderate cardinalities.
      The hot scan over ~7-8 M l1 rows (filter + binary-search + scatter) is
      fused into a single Triton kernel to minimise HBM passes.

    Params:
      nation_name: nation filter (default 'SAUDI ARABIA').
      orderstatus: order status filter (default 'F').
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders   = tables["orders"]
    df_nation   = tables["nation"]

    # ------------------------------------------------------------------
    # 1.  Dimension: nation -> supplier list with dense integer IDs
    # ------------------------------------------------------------------
    nation_keys = df_nation[df_nation["n_name"] == nation_name]["n_nationkey"]
    nk_set      = set(nation_keys.to_pandas().tolist())

    supp_filt = df_supplier[df_supplier["s_nationkey"].isin(nk_set)][["s_suppkey", "s_name"]]
    supp_filt = supp_filt.sort_values("s_name").reset_index(drop=True)
    supp_filt["supp_id"] = cudf.Series(range(len(supp_filt)), dtype="int32")

    # ------------------------------------------------------------------
    # 2.  Orders filter
    # ------------------------------------------------------------------
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # ------------------------------------------------------------------
    # 3.  Lineitem joined to orders_f (restrict to status-F orders only)
    #     Compute late flag once.
    # ------------------------------------------------------------------
    li_need = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    li_all  = li_need.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey", how="inner")
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # ------------------------------------------------------------------
    # 4.  Per-orderkey aggregates (cuDF groupby — efficient GPU hash)
    # ------------------------------------------------------------------
    # distinct suppliers per orderkey
    dedup_supp   = li_all[["l_orderkey", "l_suppkey"]].drop_duplicates()
    distinct_supp = (
        dedup_supp.groupby("l_orderkey", sort=False)
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]
    distinct_supp["distinct_supp"] = distinct_supp["distinct_supp"].astype("int32")

    # distinct late suppliers per orderkey
    late_rows    = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = (
        late_rows.groupby("l_orderkey", sort=False)
        .size()
        .reset_index()
    )
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]
    late_distinct["late_distinct_supp"] = late_distinct["late_distinct_supp"].astype("int32")

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # ------------------------------------------------------------------
    # 5.  l1 rows: lineitem rows belonging to nation suppliers
    # ------------------------------------------------------------------
    l1 = li_all.merge(supp_filt[["s_suppkey", "supp_id"]],
                      left_on="l_suppkey", right_on="s_suppkey", how="inner")

    # Sort l1 by orderkey so Triton binary-search is cache-friendly
    l1 = l1.sort_values("l_orderkey").reset_index(drop=True)

    # ------------------------------------------------------------------
    # 6.  Tensorize
    # ------------------------------------------------------------------
    l1_orderkey_t  = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppid_t    = torch.as_tensor(l1["supp_id"].to_cupy(),    dtype=torch.int32)
    l1_late_t      = torch.as_tensor(l1["late"].to_cupy(),       dtype=torch.int8)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(),         dtype=torch.int64)
    lo_distinct_t  = torch.as_tensor(agg["distinct_supp"].to_cupy(),      dtype=torch.int32)
    lo_late_dist_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)

    num_suppliers = int(len(supp_filt))

    # ------------------------------------------------------------------
    # 7.  Fused Triton scan
    # ------------------------------------------------------------------
    counts_t = _launch_q21(
        l1_orderkey_t, l1_suppid_t, l1_late_t,
        lo_orderkeys_t, lo_distinct_t, lo_late_dist_t,
        num_suppliers,
    )

    # ------------------------------------------------------------------
    # 8.  Build result
    # ------------------------------------------------------------------
    counts_np = counts_t.cpu().numpy()
    nonzero   = np.nonzero(counts_np)[0]

    if len(nonzero) == 0:
        return cudf.DataFrame({"s_name":  cudf.Series([], dtype="object"),
                               "numwait": cudf.Series([], dtype="int64")})

    names_pd = supp_filt["s_name"].to_pandas()
    result = cudf.DataFrame({
        "s_name":  cudf.Series(names_pd.iloc[nonzero].values),
        "numwait": cudf.Series(counts_np[nonzero].astype(np.int64)),
    })
    result = (
        result
        .sort_values(["numwait", "s_name"], ascending=[False, True])
        .head(100)
        .reset_index(drop=True)
    )
    return result
