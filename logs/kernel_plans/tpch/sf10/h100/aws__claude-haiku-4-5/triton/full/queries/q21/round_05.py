import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import numpy as np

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
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q21_fused_filter_agg(
    l1_orderkey_ptr,
    l1_late_ptr,
    supp_ids_ptr,
    lo_orderkeys_ptr,
    lo_distinct_supp_ptr,
    lo_late_distinct_supp_ptr,
    idx_map_ptr,
    out_ptr,
    n_elements,
    num_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: for each l1 row, look up precomputed index in sorted orderkeys,
    then apply filter logic and atomically increment supplier count.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load l1 row data and precomputed indices
    l1_late = tl.load(l1_late_ptr + offs, mask=mask, other=0)
    supp_ids = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    idx = tl.load(idx_map_ptr + offs, mask=mask, other=-1)
    
    # Load aggregates using precomputed indices
    idx_safe = tl.where(idx >= 0, idx, 0)
    distinct_supp = tl.load(lo_distinct_supp_ptr + idx_safe, mask=(idx >= 0), other=0)
    late_distinct_supp = tl.load(lo_late_distinct_supp_ptr + idx_safe, mask=(idx >= 0), other=0)
    
    # Apply filter logic
    keep = (
        mask
        & (l1_late == 1)
        & (distinct_supp >= 2)
        & (late_distinct_supp <= 1)
        & (supp_ids >= 0)
        & (idx >= 0)
    )
    
    # Atomic add: convert mask to int and use scatter semantics
    sel_supp = tl.where(keep, supp_ids, -1)
    incr = tl.where(keep, 1, 0)
    
    # Per-element atomic add
    for i in range(BLOCK_SIZE):
        idx_i = tl.load(sel_supp + i)
        if idx_i >= 0 and idx_i < num_suppliers:
            tl.atomic_add(out_ptr + idx_i, incr[i] if i < BLOCK_SIZE else 0)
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
    Core query logic using reference searchsorted approach but with optimized host-side index mapping.
    
    Returns:
      (supp_idx_t, counts_t): supplier indices and their counts.
    """
    # Use torch.searchsorted on GPU to find indices (faster than binary search in kernel)
    idx = torch.searchsorted(lo_orderkeys, l1_orderkey)
    distinct_supp = lo_distinct_supp[idx]
    late_distinct_supp = lo_late_distinct_supp[idx]

    # Apply filter logic
    exists_other = distinct_supp >= 2
    not_exists_other_late = late_distinct_supp <= 1
    mask = l1_late & exists_other & not_exists_other_late & (supp_ids >= 0)

    sel_supp = supp_ids[mask]
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=sel_supp.device)
    ones = torch.ones_like(sel_supp, dtype=torch.int64)
    counts.scatter_add_(0, sel_supp.to(torch.int64), ones)
    
    supp_idx_t = torch.arange(num_suppliers, device=counts.device, dtype=torch.int64)
    return supp_idx_t, counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    
    Description:
      For each supplier in the given nation, count orders of status orderstatus
      where the supplier's lineitem was late, another supplier also shipped the order,
      and no other supplier was late on that order.
      
      Execution:
      1. cuDF: filter nation → supplier, filter orders by status, join lineitem
      2. cuDF: compute per-orderkey aggregates (distinct suppliers, distinct late suppliers)
      3. cuDF: build l1 rows (supplier + orders filter join)
      4. GPU-accelerated filter and aggregate:
         - Use torch.searchsorted for fast orderkey lookup (faster than kernel binary search)
         - Apply filter predicates in registers
         - Use scatter_add for efficient aggregation
      5. cuDF: format results, sort, limit
    
    Params:
      nation_name (str): nation name filter (default "SAUDI ARABIA").
      orderstatus (str): order status filter (default "F").
    
    Returns:
      cudf.DataFrame with columns ["s_name", "numwait"] sorted by numwait DESC, s_name ASC, limit 100.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # Filter nation -> supplier
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    # Filter orders by status
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # --- Compute per-orderkey aggregates over FULL lineitem (restricted to orders_f) ---
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    # distinct suppliers per orderkey
    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    # distinct late suppliers per orderkey
    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # --- Build l1 rows: supplier join + orders filter ---
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # Convert to GPU tensors
    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppkey_t = torch.as_tensor(l1["l_suppkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64)

    num_suppliers = len(supp_n)

    # Run GPU filter and aggregate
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

    # Build result DataFrame
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx_t)].reset_index(drop=True),
        "numwait": cudf.Series(counts_t),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    
    return result
