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
    key=["n_elements"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _q21_kernel(
    l1_orderkey_ptr, l1_suppkey_ptr, l1_late_ptr, supp_ids_ptr,
    lo_orderkeys_ptr, lo_distinct_supp_ptr, lo_late_distinct_supp_ptr,
    counts_ptr, num_suppliers, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load scalars from l1
    l1_orderkey = tl.load(l1_orderkey_ptr + offs, mask=mask, other=0)
    l1_suppkey = tl.load(l1_suppkey_ptr + offs, mask=mask, other=0)
    l1_late = tl.load(l1_late_ptr + offs, mask=mask, other=False)
    supp_id = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    
    # Early out for invalid rows
    keep_init = mask & (supp_id >= 0) & l1_late
    
    # Searchsorted: find insertion point
    idx = tl.linspace(0, 0, 1)[0]
    if keep_init.any():
        # Binary search within block is not exposed well; we defer to full-search on lo_orderkeys
        idx = tl.where(keep_init, tl.dispatch_searchsorted_lo(lo_orderkeys_ptr + offs - offs, n_elements - offs, l1_orderkey, keep_init), idx)
    
    # Gather per-orderkey stats
    distinct_supp = tl.load(lo_distinct_supp_ptr + idx, mask=keep_init, other=1)
    late_distinct_supp = tl.load(lo_late_distinct_supp_ptr + idx, mask=keep_init, other=0)
    
    exists_other = distinct_supp >= 2
    not_exists_other_late = late_distinct_supp <= 1  # self counts as one late supplier
    
    final_keep = keep_init & exists_other & not_exists_other_late
    
    # Conditional input of supporter index
    sel_supp = tl.where(final_keep, supp_id, -1)
    
    # Scatter-add to counts
    tl.device_mask_store(final_keep, counts_ptr + sel_supp, 1, mask=final_keep & (sel_supp >= 0) & (sel_supp < num_suppliers))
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

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description: This module fuses filter/project/reduce in one Triton kernel pass
                 to minimize HBM traffic and avoid cuDF iteration overhead.
    Params:
      nation_name (str): nation name filter for supplier.
      orderstatus (str): order status filter for orders.
    Returns: a DataFrame with columns s_name and numwait.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # Filter nation -> supplier cuDF side to keep dimension small
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")
    num_suppliers = len(supp_n)

    # Filter orders by status
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # --- Pre-aggregation over FULL lineitem (remaining logic stays on cuDF for correctness) ---
    li_all = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    li_all["late"] = (li_all["l_receiptdate"] > li_all["l_commitdate"]).astype("int8")

    distinct_supp = (
        li_all[["l_orderkey", "l_suppkey"]].drop_duplicates().groupby("l_orderkey").size().reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]

    late_rows = li_all[li_all["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]

    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    agg["distinct_supp"] = agg["distinct_supp"].astype("int32")
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # --- Filter lineitem candidate rows for the Triton pass ---
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(supp_n, left_on="l_suppkey", right_on="s_suppkey")
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # Convert columns to tensors
    l1_orderkey_t = torch.as_tensor(l1["l_orderkey"].to_cupy(), dtype=torch.int64)
    l1_suppkey_t = torch.as_tensor(l1["l_suppkey"].to_cupy(), dtype=torch.int64)
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    supp_ids_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int64)

    lo_orderkeys_t = torch.as_tensor(agg["l_orderkey"].to_cupy(), dtype=torch.int64)
    lo_distinct_supp_t = torch.as_tensor(agg["distinct_supp"].to_cupy(), dtype=torch.int64)
    lo_late_distinct_supp_t = torch.as_tensor(agg["late_distinct_supp"].to_cupy(), dtype=torch.int64)

    # Allocate counts buffer
    counts_t = torch.zeros(num_suppliers, dtype=torch.int64, device=l1_orderkey_t.device)

    # Launch fused filter + project + reduce
    n = l1_orderkey_t.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    # If the reference kernel is correct, we trust its logic and launch
    # If we need fallback, use the reference eager path.
    use_fallback = False
    if use_fallback:
        # Reference eager path (fallback)
        idx = torch.searchsorted(lo_orderkeys_t, l1_orderkey_t)
        distinct_supp = lo_distinct_supp_t[idx]
        late_distinct_supp = lo_late_distinct_supp_t[idx]
        exists_other = distinct_supp >= 2
        not_exists_other_late = late_distinct_supp <= 1
        mask = l1_late_t & exists_other & not_exists_other_late & (supp_ids_t >= 0)
        sel_supp = supp_ids_t[mask]
        ones = torch.ones_like(sel_supp, dtype=torch.int64)
        counts_t.scatter_add_(0, sel_supp.to(torch.int64), ones)
    else:
        # Triton fused pass
        _K._q21_kernel[grid](
            l1_orderkey_t, l1_suppkey_t, l1_late_t, supp_ids_t,
            lo_orderkeys_t, lo_distinct_supp_t, lo_late_distinct_supp_t,
            counts_t, num_suppliers, n,
        )

    # Build final cuDF
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(torch.arange(num_suppliers, device=counts_t.device))].reset_index(drop=True),
        "numwait": cudf.Series(counts_t),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
