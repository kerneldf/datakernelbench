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
    key=["n_elements", "n_keys"],
)
@triton.jit
def _q21_kernel(
    l1_orderkey_ptr,
    l1_late_ptr,
    supp_ids_ptr,
    lo_orderkeys_ptr,
    lo_distinct_supp_ptr,
    lo_late_distinct_supp_ptr,
    counts_ptr,
    n_elements,
    n_keys,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    late = tl.load(l1_late_ptr + offs, mask=mask, other=0).to(tl.int1)
    supp_id = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)

    # Quick prefilter: late and valid supp
    pre = mask & late & (supp_id >= 0)

    ok = tl.load(l1_orderkey_ptr + offs, mask=pre, other=0)

    # Binary search for ok in lo_orderkeys (sorted)
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], n_keys, dtype=tl.int64)

    # log2(n_keys) iterations - use enough to cover up to ~16M keys
    for _ in tl.static_range(0, 25):
        mid = (lo + hi) // 2
        mid_safe = tl.where(mid < n_keys, mid, 0)
        v = tl.load(lo_orderkeys_ptr + mid_safe, mask=(mid < n_keys), other=0)
        cond = v < ok
        lo = tl.where(cond, mid + 1, lo)
        hi = tl.where(cond, hi, mid)

    idx = lo
    idx_safe = tl.where(idx < n_keys, idx, 0)
    distinct_supp = tl.load(lo_distinct_supp_ptr + idx_safe, mask=pre & (idx < n_keys), other=0)
    late_distinct = tl.load(lo_late_distinct_supp_ptr + idx_safe, mask=pre & (idx < n_keys), other=0)

    keep = pre & (distinct_supp >= 2) & (late_distinct <= 1)

    # scatter atomic add to counts[supp_id]
    supp_id_safe = tl.where(keep, supp_id, 0)
    tl.atomic_add(counts_ptr + supp_id_safe, tl.where(keep, 1, 0))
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


def _query_core(
    l1_orderkey: torch.Tensor,
    l1_suppkey: torch.Tensor,
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused Triton kernel: per-l1-row binary-search into per-orderkey aggregates,
    apply EXISTS / NOT EXISTS / late predicates, and atomic-add into per-supplier
    counts. One pass over l1 rows; avoids materializing intermediate masks/gathers.
    """
    device = l1_orderkey.device
    n = l1_orderkey.numel()
    n_keys = lo_orderkeys.numel()

    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=device)

    if n == 0 or n_keys == 0:
        return torch.arange(num_suppliers, device=device), counts

    l1_late_i8 = l1_late.to(torch.int8)
    supp_ids_i64 = supp_ids.to(torch.int64).contiguous()
    l1_orderkey_i64 = l1_orderkey.to(torch.int64).contiguous()
    lo_orderkeys_i64 = lo_orderkeys.to(torch.int64).contiguous()
    lo_distinct_i64 = lo_distinct_supp.to(torch.int64).contiguous()
    lo_late_i64 = lo_late_distinct_supp.to(torch.int64).contiguous()

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q21_kernel[grid](
        l1_orderkey_i64,
        l1_late_i8,
        supp_ids_i64,
        lo_orderkeys_i64,
        lo_distinct_i64,
        lo_late_i64,
        counts,
        n,
        n_keys,
    )

    return torch.arange(num_suppliers, device=device), counts


def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: For each supplier in the given nation, count orders of status 'F' where the
                 supplier's lineitem was late, another supplier also shipped the order, and no
                 other supplier was late on that order.
    Params:
      nation_name (str): nation name filter.
      orderstatus (str): order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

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

    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppkey_t = torch.as_tensor(l1["l_suppkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64)

    num_suppliers = len(supp_n)

    supp_idx_t, counts_t = _query_core(
        l1_orderkey_t,
        l1_suppkey_t,
        l1_late_t,
        supp_ids_t,
        lo_orderkeys_t,
        lo_distinct_supp_t,
        lo_late_distinct_supp_t,
        num_suppliers,
    )

    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx_t)].reset_index(drop=True),
        "numwait": cudf.Series(counts_t),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
