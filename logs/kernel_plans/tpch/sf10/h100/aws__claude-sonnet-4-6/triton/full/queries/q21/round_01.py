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
# Triton kernel source — written to disk before first use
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
def _q21_scatter_kernel(
    orderkey_ptr,       # int64 l1 orderkey
    suppid_ptr,         # int32 supplier index (-1 if not in nation)
    late_ptr,           # int8  l1 late flag
    lo_orderkeys_ptr,   # int64 sorted unique orderkeys (lookup table)
    lo_distinct_ptr,    # int32 distinct suppkeys per orderkey
    lo_late_dist_ptr,   # int32 distinct late suppkeys per orderkey
    counts_ptr,         # int64 output counts (num_suppliers)
    n_elements,         # number of l1 rows
    lo_n,               # length of lookup table
    num_suppliers,      # length of counts array
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    suppid  = tl.load(suppid_ptr  + offs, mask=mask, other=-1)
    late    = tl.load(late_ptr    + offs, mask=mask, other=0)
    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=-1)

    # Early exit: must be a valid nation supplier and late
    keep = mask & (suppid >= 0) & (late == 1)

    # For kept rows, binary-search orderkey in lo_orderkeys
    # We use a simple 20-iteration bisect (log2(60M) ~ 26)
    lo_idx = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi_idx = tl.full([BLOCK_SIZE], lo_n, dtype=tl.int64)

    # 26 iterations covers up to 2^26 ~ 67M entries
    for _ in tl.static_range(26):
        mid = (lo_idx + hi_idx) >> 1
        mid_val = tl.load(lo_orderkeys_ptr + mid, mask=keep, other=0)
        go_right = mid_val < orderkey
        lo_idx = tl.where(keep & go_right, mid + 1, lo_idx)
        hi_idx = tl.where(keep & ~go_right, mid, hi_idx)

    idx = lo_idx  # lo_idx == insertion point == exact index if found

    distinct  = tl.load(lo_distinct_ptr  + idx, mask=keep, other=0)
    late_dist = tl.load(lo_late_dist_ptr + idx, mask=keep, other=0)

    # EXISTS another supplier: distinct >= 2
    exists_other = distinct >= 2
    # NOT EXISTS another late supplier: late_dist <= 1 (only l1 itself)
    no_other_late = late_dist <= 1

    keep = keep & exists_other & no_other_late

    # Scatter-add 1 to counts[suppid]
    suppid_i64 = suppid.to(tl.int64)
    tl.atomic_add(counts_ptr + suppid_i64, tl.where(keep, 1, 0).to(tl.int64), mask=keep)
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q21_triton_")
    path = os.path.join(tmpdir, "_q21_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q21_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------
def _launch_q21(
    orderkey_t: torch.Tensor,    # int64
    suppid_t: torch.Tensor,      # int32
    late_t: torch.Tensor,        # int8
    lo_orderkeys_t: torch.Tensor,  # int64 sorted
    lo_distinct_t: torch.Tensor,   # int32
    lo_late_dist_t: torch.Tensor,  # int32
    num_suppliers: int,
) -> torch.Tensor:
    """
    Launch fused Triton kernel: filter l1 rows → binary-search orderkey stats
    → scatter-add into per-supplier count.

    Memory-bound: one pass over l1 columns + indexed lookups in lo tables.
    """
    n = orderkey_t.numel()
    lo_n = lo_orderkeys_t.numel()
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=orderkey_t.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q21_scatter_kernel[grid](
        orderkey_t, suppid_t, late_t,
        lo_orderkeys_t, lo_distinct_t, lo_late_dist_t,
        counts, n, lo_n, num_suppliers,
    )
    return counts


# ---------------------------------------------------------------------------
# run_query
# ---------------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 — Suppliers Who Kept Orders Waiting.

    Description:
      cuDF handles joins, string filters, and per-orderkey aggregations (small
      intermediate tables).  The hot path — scanning ~7-8 M l1 rows, applying
      4 predicates, and accumulating per-supplier counts — is handled by a
      single fused Triton kernel (_q21_scatter_kernel):
        1. Load orderkey / suppid / late flags (coalesced int columns).
        2. In-register predicates (suppid>=0, late==1, exists_other, no_other_late).
        3. Binary-search the sorted orderkey lookup table (26 iters, register only).
        4. tl.atomic_add into counts[suppid] — one pass, no temporary tensors.
      This eliminates three separate torch ops (searchsorted + fancy-index ×2 +
      scatter_add) and the associated temporary HBM allocations.

    Params:
      nation_name (str): Filter nation name (default 'SAUDI ARABIA').
      orderstatus (str): Filter orders by o_orderstatus (default 'F').
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders   = tables["orders"]
    df_nation   = tables["nation"]

    # ---- cuDF: dimension filters (small tables) ----------------------------
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # ---- cuDF: per-orderkey aggregates over full lineitem ------------------
    # Restrict to status-F orders only to keep tables manageable
    li_cols = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    li_all = li_cols.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")

    # late flag for each lineitem row
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # distinct suppliers per orderkey
    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey", sort=True)
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # distinct LATE suppliers per orderkey
    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey", sort=True).size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"]      = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # ---- cuDF: build l1 rows (nation suppliers × orders_f) ----------------
    l1 = li_cols.merge(supp_n, left_on="l_suppkey", right_on="s_suppkey")
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("int8")

    # ---- Tensorize --------------------------------------------------------
    l1_orderkey_t   = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppid_t     = torch.as_tensor(l1["supp_id"].to_cupy(),    dtype=torch.int32)
    l1_late_t       = torch.as_tensor(l1["late"].to_cupy(),       dtype=torch.int8)

    lo_orderkeys_t  = torch.as_tensor(agg["l_orderkey"].to_cupy(),          dtype=torch.int64)
    lo_distinct_t   = torch.as_tensor(agg["distinct_supp"].to_cupy(),       dtype=torch.int32)
    lo_late_dist_t  = torch.as_tensor(agg["late_distinct_supp"].to_cupy(),  dtype=torch.int32)

    num_suppliers = int(len(supp_n))

    # ---- Fused Triton kernel ----------------------------------------------
    counts_t = _launch_q21(
        l1_orderkey_t, l1_suppid_t, l1_late_t,
        lo_orderkeys_t, lo_distinct_t, lo_late_dist_t,
        num_suppliers,
    )

    # ---- Build result ------------------------------------------------------
    counts_cpu = counts_t.cpu().numpy()
    supp_name_host = supp_n["s_name"].to_pandas()

    nonzero = np.nonzero(counts_cpu)[0]
    if len(nonzero) == 0:
        return cudf.DataFrame({"s_name": cudf.Series([], dtype="object"),
                               "numwait": cudf.Series([], dtype="int64")})

    result_df = cudf.DataFrame({
        "s_name":   cudf.Series(supp_name_host.iloc[nonzero].values),
        "numwait":  cudf.Series(counts_cpu[nonzero].astype(np.int64)),
    })
    result_df = (
        result_df
        .sort_values(["numwait", "s_name"], ascending=[False, True])
        .head(100)
        .reset_index(drop=True)
    )
    return result_df
