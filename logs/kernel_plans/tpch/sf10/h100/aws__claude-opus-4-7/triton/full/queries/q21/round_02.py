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
      cuDF performs joins and the per-orderkey aggregations (drop_duplicates +
      groupby), which it implements with fast hash-based primitives. A single
      fused Triton kernel then handles the hot per-row pipeline: filter late
      l1 rows for target suppliers, binary-search per-order stats, apply EXISTS
      / NOT EXISTS predicates, and atomically increment per-supplier counts.
      This avoids materializing intermediate masks/temporaries and reduces
      Python/cuDF round-trips on the hot path.

    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter ('F').
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # Filter nation -> supplier (small)
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    num_suppliers = len(supp_n)
    supp_n["supp_id"] = cudf.Series(range(num_suppliers), dtype="int32")

    # Filter orders by status
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # Per-order aggregates over full lineitem restricted to orders_f
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # Build l1 rows: supplier join + orders filter
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("int8")

    if len(l1) == 0 or num_suppliers == 0:
        return cudf.DataFrame({
            "s_name": cudf.Series([], dtype="object"),
            "numwait": cudf.Series([], dtype="int64"),
        })

    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.int8)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int32)
    lo_late_distinct_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int32)

    counts = _launch_q21_count(
        l1_orderkey_t, l1_late_t, supp_ids_t,
        lo_orderkeys_t, lo_distinct_supp_t, lo_late_distinct_t,
        num_suppliers,
    )

    supp_idx = torch.arange(num_suppliers, device=counts.device)
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx)].reset_index(drop=True),
        "numwait": cudf.Series(counts),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
