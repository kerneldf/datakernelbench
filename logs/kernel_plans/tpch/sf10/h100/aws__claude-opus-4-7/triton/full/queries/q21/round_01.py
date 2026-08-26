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
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_orders"],
)
@triton.jit
def _agg_orders_kernel(
    seg_off_ptr,        # int64[n_orders+1]: segment offsets into sorted lineitem
    suppkey_ptr,        # int64[n_li]: l_suppkey
    late_ptr,           # int8[n_li]: 1 if late else 0
    distinct_supp_ptr,  # int32[n_orders] OUT
    late_distinct_ptr,  # int32[n_orders] OUT
    n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    start = tl.load(seg_off_ptr + offs, mask=mask, other=0)
    end = tl.load(seg_off_ptr + offs + 1, mask=mask, other=0)

    # Within-segment processing: count distinct suppliers (and distinct late suppliers).
    # Suppliers per order in TPC-H Q21 are typically <= 7 (orders rarely exceed a handful of lineitems).
    # We use a simple O(K^2) per-segment dedup loop, capped at MAX_SEG.
    MAX_SEG: tl.constexpr = 16

    distinct_count = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    late_distinct_count = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

    # We process each "slot" k in [0, MAX_SEG). For lane i, slot k is valid if k < (end - start).
    # We need to know, for slot k, whether suppkey[start+k] equals any suppkey[start+j] for j < k.
    # If not seen before, increment distinct_count. If late and not seen-before-as-late, increment late_distinct_count.

    for k in tl.static_range(0, MAX_SEG):
        idx_k = start + k
        valid_k = mask & (k < (end - start))
        sk = tl.load(suppkey_ptr + idx_k, mask=valid_k, other=-1)
        lk = tl.load(late_ptr + idx_k, mask=valid_k, other=0)

        # Check duplicates against j < k
        dup_supp = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
        dup_late_supp = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
        for j in tl.static_range(0, MAX_SEG):
            # only consider j < k
            if j < k:
                idx_j = start + j
                valid_j = mask & (j < (end - start))
                sj = tl.load(suppkey_ptr + idx_j, mask=valid_j, other=-2)
                lj = tl.load(late_ptr + idx_j, mask=valid_j, other=0)
                eq = valid_j & (sj == sk)
                dup_supp = dup_supp | eq
                dup_late_supp = dup_late_supp | (eq & (lj != 0))

        add_supp = valid_k & (~dup_supp)
        distinct_count = distinct_count + tl.where(add_supp, 1, 0).to(tl.int32)

        add_late = valid_k & (lk != 0) & (~dup_late_supp)
        late_distinct_count = late_distinct_count + tl.where(add_late, 1, 0).to(tl.int32)

    tl.store(distinct_supp_ptr + offs, distinct_count, mask=mask)
    tl.store(late_distinct_ptr + offs, late_distinct_count, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_l1"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _q21_count_kernel(
    l1_orderkey_ptr,        # int64[n_l1]
    l1_late_ptr,            # int8[n_l1]
    supp_ids_ptr,           # int32[n_l1] (-1 if no match)
    lo_orderkeys_ptr,       # int64[n_orders] sorted
    lo_distinct_supp_ptr,   # int32[n_orders]
    lo_late_distinct_ptr,   # int32[n_orders]
    counts_ptr,             # int64[num_suppliers] OUT
    n_l1,
    n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_l1

    late = tl.load(l1_late_ptr + offs, mask=mask, other=0)
    sid = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)

    pre_keep = mask & (late != 0) & (sid >= 0)

    ok = tl.load(l1_orderkey_ptr + offs, mask=pre_keep, other=0)

    # binary search lo_orderkeys for ok
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], n_orders, dtype=tl.int32)
    # ceil(log2(n_orders)) iterations is enough; use a safe upper bound.
    for _ in tl.static_range(0, 32):
        mid = (lo + hi) // 2
        mid_ok = tl.load(lo_orderkeys_ptr + mid, mask=(mid < n_orders) & pre_keep, other=0)
        cond = mid_ok < ok
        lo = tl.where(cond, mid + 1, lo)
        hi = tl.where(cond, hi, mid)

    idx = lo
    in_range = pre_keep & (idx < n_orders)
    dsupp = tl.load(lo_distinct_supp_ptr + idx, mask=in_range, other=0)
    ldsupp = tl.load(lo_late_distinct_ptr + idx, mask=in_range, other=0)

    keep = in_range & (dsupp >= 2) & (ldsupp <= 1)

    # atomic_add per-row into counts[sid]
    sid64 = sid.to(tl.int64)
    one = tl.full([BLOCK_SIZE], 1, dtype=tl.int64)
    tl.atomic_add(counts_ptr + sid64, one, mask=keep)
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


def _launch_agg_orders(
    seg_off: torch.Tensor,
    suppkey_sorted: torch.Tensor,
    late_sorted: torch.Tensor,
    n_orders: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = suppkey_sorted.device
    distinct_supp = torch.empty(n_orders, dtype=torch.int32, device=device)
    late_distinct = torch.empty(n_orders, dtype=torch.int32, device=device)
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._agg_orders_kernel[grid](
        seg_off, suppkey_sorted, late_sorted,
        distinct_supp, late_distinct,
        n_orders,
    )
    return distinct_supp, late_distinct


def _launch_q21_count(
    l1_orderkey: torch.Tensor,
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    device = l1_orderkey.device
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=device)
    n_l1 = l1_orderkey.numel()
    n_orders = lo_orderkeys.numel()
    if n_l1 == 0 or n_orders == 0:
        return counts
    grid = lambda meta: (triton.cdiv(n_l1, meta["BLOCK_SIZE"]),)
    _K._q21_count_kernel[grid](
        l1_orderkey, l1_late, supp_ids,
        lo_orderkeys, lo_distinct_supp, lo_late_distinct,
        counts, n_l1, n_orders,
    )
    return counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.

    Description:
      cuDF performs the small joins (nation->supplier, lineitem<->orders) and a sort by
      l_orderkey to build per-order segments. Two fused Triton kernels then run on GPU:
        1) `_agg_orders_kernel`: per-order distinct supplier and distinct-late-supplier
           counts via a small O(K^2) intra-segment dedup (orders typically have <= 7 lines).
        2) `_q21_count_kernel`: filter l1 rows (late & supplier in nation), binary-search
           per-order stats, apply EXISTS / NOT EXISTS predicates, and atomically increment
           per-supplier counts. This avoids the cuDF drop_duplicates + groupby + merge
           pipeline of the reference plan and keeps the hot path in a single fused pass.

    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter ('F').
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # --- Small joins on cuDF: filter nation -> supplier, sort by name, assign supp_id ---
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    num_suppliers = len(supp_n)
    supp_n["supp_id"] = cudf.Series(range(num_suppliers), dtype="int32")

    # --- Filter orders by status ---
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # --- Restrict lineitem to orders_f, compute late flag, sort by l_orderkey for segmentation ---
    li = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    li["late"] = (li["l_receiptdate"] > li["l_commitdate"]).astype("int8")
    li = li.sort_values("l_orderkey").reset_index(drop=True)

    # Unique orderkeys + segment offsets via cuDF
    # Use value_counts (sorted) -> cumulative offsets
    ok_series = li["l_orderkey"]
    n_li = len(li)

    # Compute unique orderkeys and counts in sorted order
    unique_ok = ok_series.unique()  # not guaranteed sorted; sort
    unique_ok = unique_ok.sort_values().reset_index(drop=True)

    # Counts per orderkey via groupby size on already-sorted li
    counts_df = li.groupby("l_orderkey").size().reset_index()
    counts_df.columns = ["l_orderkey", "cnt"]
    counts_df = counts_df.sort_values("l_orderkey").reset_index(drop=True)

    # Build segment offsets: prefix-sum of counts
    counts_t = torch.as_tensor(counts_df["cnt"].to_cupy(), dtype=torch.int64)
    n_orders = counts_t.numel()
    seg_off = torch.empty(n_orders + 1, dtype=torch.int64, device=counts_t.device)
    seg_off[0] = 0
    torch.cumsum(counts_t, dim=0, out=seg_off[1:])

    suppkey_sorted_t = torch.as_tensor(li["l_suppkey"].to_cupy(), dtype=torch.int64)
    late_sorted_t = torch.as_tensor(li["late"].to_cupy(), dtype=torch.int8)
    lo_orderkeys_t = torch.as_tensor(counts_df["l_orderkey"].to_cupy(), dtype=torch.int64)

    # --- Kernel 1: per-order distinct supplier + distinct late supplier counts ---
    lo_distinct_supp_t, lo_late_distinct_t = _launch_agg_orders(
        seg_off, suppkey_sorted_t, late_sorted_t, n_orders
    )

    # --- Build l1 rows: lineitem joined with target suppliers, restricted to orders_f ---
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("int8")

    if len(l1) == 0:
        result = cudf.DataFrame({
            "s_name": cudf.Series([], dtype="object"),
            "numwait": cudf.Series([], dtype="int64"),
        })
        return result

    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.int8)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

    # --- Kernel 2: fused filter + bsearch + EXISTS/NOT EXISTS + per-supplier count ---
    counts = _launch_q21_count(
        l1_orderkey_t, l1_late_t, supp_ids_t,
        lo_orderkeys_t, lo_distinct_supp_t, lo_late_distinct_t,
        num_suppliers,
    )

    # --- Build result on cuDF ---
    supp_idx = torch.arange(num_suppliers, device=counts.device)
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx)].reset_index(drop=True),
        "numwait": cudf.Series(counts),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
