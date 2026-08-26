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

@triton.jit
def _agg_per_order_kernel(
    seg_off_ptr,            # int64[n_orders+1]
    suppkey_ptr,            # int64[n_li] sorted by orderkey
    late_ptr,               # int8[n_li]
    distinct_supp_ptr,      # int32[n_orders] OUT
    late_distinct_ptr,      # int32[n_orders] OUT
    n_orders,
    BLOCK_SIZE: tl.constexpr,
    MAX_SEG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    start = tl.load(seg_off_ptr + offs, mask=mask, other=0)
    end = tl.load(seg_off_ptr + offs + 1, mask=mask, other=0)
    seg_len = end - start

    distinct_count = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    late_distinct_count = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

    for k in tl.static_range(0, MAX_SEG):
        valid_k = mask & (k < seg_len)
        idx_k = start + k
        sk = tl.load(suppkey_ptr + idx_k, mask=valid_k, other=-1)
        lk = tl.load(late_ptr + idx_k, mask=valid_k, other=0)

        dup_supp = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
        dup_late = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
        for j in tl.static_range(0, MAX_SEG):
            if j < k:
                valid_j = mask & (j < seg_len)
                idx_j = start + j
                sj = tl.load(suppkey_ptr + idx_j, mask=valid_j, other=-2)
                lj = tl.load(late_ptr + idx_j, mask=valid_j, other=0)
                eq = valid_j & (sj == sk)
                dup_supp = dup_supp | eq
                dup_late = dup_late | (eq & (lj != 0))

        add_supp = valid_k & (~dup_supp)
        distinct_count = distinct_count + tl.where(add_supp, 1, 0).to(tl.int32)
        add_late = valid_k & (lk != 0) & (~dup_late)
        late_distinct_count = late_distinct_count + tl.where(add_late, 1, 0).to(tl.int32)

    tl.store(distinct_supp_ptr + offs, distinct_count, mask=mask)
    tl.store(late_distinct_ptr + offs, late_distinct_count, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 3]
    ],
    key=["n_l1"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _q21_count_kernel(
    l1_orderkey_ptr,        # int64[n_l1]
    l1_late_ptr,            # int8[n_l1]
    supp_ids_ptr,           # int32[n_l1]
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

    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], n_orders, dtype=tl.int32)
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


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.

    Description:
      cuDF performs the small joins and produces a single lineitem-restricted
      table sorted by l_orderkey. A Triton kernel computes per-order distinct
      supplier counts (and distinct-late counts) using small in-segment dedup
      (TPC-H lineitems per order are typically <= 7). A second fused Triton
      kernel filters l1 rows, binary-searches per-order stats, applies the
      EXISTS / NOT EXISTS predicates, and atomically increments per-supplier
      counts. This replaces the cuDF drop_duplicates+groupby+merge passes from
      the reference plan with a single fused GPU pipeline.

    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter ('F').
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # --- Small joins ---
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    num_suppliers = len(supp_n)
    if num_suppliers == 0:
        return cudf.DataFrame({
            "s_name": cudf.Series([], dtype="object"),
            "numwait": cudf.Series([], dtype="int64"),
        })
    supp_n["supp_id"] = cudf.Series(range(num_suppliers), dtype="int32")

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # Restrict lineitem to orders_f, compute late, sort by orderkey for segmentation
    li = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]]
    li["late"] = (li["l_receiptdate"] > li["l_commitdate"]).astype("int8")
    li = li.sort_values("l_orderkey").reset_index(drop=True)

    # Per-order counts (groupby size on already-sorted, unique orderkeys come out sorted)
    counts_df = li.groupby("l_orderkey").size().reset_index()
    counts_df.columns = ["l_orderkey", "cnt"]
    counts_df = counts_df.sort_values("l_orderkey").reset_index(drop=True)

    counts_t = torch.as_tensor(counts_df["cnt"].to_cupy(), dtype=torch.int64)
    n_orders = counts_t.numel()
    if n_orders == 0:
        return cudf.DataFrame({
            "s_name": cudf.Series([], dtype="object"),
            "numwait": cudf.Series([], dtype="int64"),
        })

    seg_off = torch.empty(n_orders + 1, dtype=torch.int64, device=counts_t.device)
    seg_off[0] = 0
    torch.cumsum(counts_t, dim=0, out=seg_off[1:])

    suppkey_sorted_t = torch.as_tensor(li["l_suppkey"].to_cupy(), dtype=torch.int64)
    late_sorted_t = torch.as_tensor(li["late"].to_cupy(), dtype=torch.int8)
    lo_orderkeys_t = torch.as_tensor(counts_df["l_orderkey"].to_cupy(), dtype=torch.int64)

    # Choose MAX_SEG based on actual maximum segment length to avoid wasted work.
    max_seg_len = int(counts_t.max().item())
    # Cap to a safe upper bound; in TPC-H this is small.
    if max_seg_len <= 8:
        MAX_SEG = 8
    elif max_seg_len <= 12:
        MAX_SEG = 12
    elif max_seg_len <= 16:
        MAX_SEG = 16
    elif max_seg_len <= 24:
        MAX_SEG = 24
    else:
        MAX_SEG = 32

    distinct_supp_t = torch.empty(n_orders, dtype=torch.int32, device=counts_t.device)
    late_distinct_t = torch.empty(n_orders, dtype=torch.int32, device=counts_t.device)

    BLOCK_SIZE_AGG = 256
    grid_agg = ((n_orders + BLOCK_SIZE_AGG - 1) // BLOCK_SIZE_AGG,)
    _K._agg_per_order_kernel[grid_agg](
        seg_off, suppkey_sorted_t, late_sorted_t,
        distinct_supp_t, late_distinct_t,
        n_orders,
        BLOCK_SIZE=BLOCK_SIZE_AGG,
        MAX_SEG=MAX_SEG,
        num_warps=4,
    )

    # --- Build l1 ---
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("int8")

    if len(l1) == 0:
        return cudf.DataFrame({
            "s_name": cudf.Series([], dtype="object"),
            "numwait": cudf.Series([], dtype="int64"),
        })

    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.int8)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=l1_orderkey_t.device)
    n_l1 = l1_orderkey_t.numel()
    grid = lambda meta: ((n_l1 + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],)
    _K._q21_count_kernel[grid](
        l1_orderkey_t, l1_late_t, supp_ids_t,
        lo_orderkeys_t, distinct_supp_t, late_distinct_t,
        counts, n_l1, n_orders,
    )

    supp_idx = torch.arange(num_suppliers, device=counts.device)
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx)].reset_index(drop=True),
        "numwait": cudf.Series(counts),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
