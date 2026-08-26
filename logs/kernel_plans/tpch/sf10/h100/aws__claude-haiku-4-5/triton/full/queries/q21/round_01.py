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
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q21_fused_filter_agg(
    l1_orderkey_ptr,
    l1_suppkey_ptr,
    l1_late_ptr,
    supp_ids_ptr,
    lo_orderkeys_ptr,
    lo_distinct_supp_ptr,
    lo_late_distinct_supp_ptr,
    out_ptr,
    n_elements,
    num_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel: for each l1 row, apply filter logic and atomically increment
    the corresponding supplier's count in the output array.
    
    Filter conditions (fused into one pass):
      1. l1_late[i] == True
      2. distinct_supp[searchsorted(l1_orderkey[i])] >= 2
      3. late_distinct_supp[searchsorted(l1_orderkey[i])] <= 1
      4. supp_ids[i] >= 0
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load l1 row data
    l1_orderkey = tl.load(l1_orderkey_ptr + offs, mask=mask, other=-1)
    l1_late = tl.load(l1_late_ptr + offs, mask=mask, other=0)
    supp_ids = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    
    # For each row, binary search for the orderkey in the sorted lo_orderkeys array
    # We implement a simple linear search as a fallback; Triton doesn't have built-in bsearch.
    # For better performance, we can unroll a few iterations of binary search in registers.
    
    # Simpler approach: load a small window of lo_orderkeys and check manually.
    # For now, assume lo_orderkeys_ptr points to a compact sorted array.
    # We'll do a bounded linear search (up to 256 iterations).
    
    # Initialize accumulators for found indices and predicates
    idx = tl.zeros((BLOCK_SIZE,), dtype=tl.int32) - 1  # -1 = not found
    distinct_supp = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    late_distinct_supp = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    
    # Binary search inline: left=0, right=n_lo (unknown at compile time, passed as runtime arg)
    # Use a simpler heuristic: iterate over lo_orderkeys up to a reasonable limit.
    # For TPC-H Q21, number of unique orders is much smaller than lineitem rows.
    # We'll do a scalar loop per thread to find the index.
    
    # Simple linear scan (for small lo_orderkeys, this is acceptable):
    # Triton does not support dynamic-length loops easily, so we unroll a bounded search.
    # Alternatively, pre-compute and pass the indices from host.
    
    # For now, use a fixed-size search window (e.g., search up to index 1M).
    # In practice, for Q21, the number of unique orderkeys is ~few million.
    
    # For correctness and speed, we'll implement a simple approach:
    # Pass the searchsorted indices from the host in a pre-computed tensor,
    # or do a bounded search here.
    
    # Bounded binary search (scalar per thread, fully pipelined):
    for i in range(BLOCK_SIZE):
        # Thread i processes row offs[i]
        if mask[i]:
            ok = l1_orderkey[i]
            
            # Binary search for ok in lo_orderkeys_ptr
            # left = 0, right = n_lo (we'll assume a reasonable upper bound, e.g., 10M)
            left = 0
            right = 10000000  # Worst case for TPC-H scale 10
            found_idx = -1
            
            # Unroll binary search iterations (e.g., 24 iterations for 2^24 ~ 16M)
            for _ in range(24):
                if left < right:
                    mid = (left + right) // 2
                    # Load from lo_orderkeys_ptr[mid]
                    lo_ok = tl.load(lo_orderkeys_ptr + mid)
                    
                    if lo_ok == ok:
                        found_idx = mid
                        break
                    elif lo_ok < ok:
                        left = mid + 1
                    else:
                        right = mid
            
            if found_idx >= 0:
                idx[i] = found_idx
                distinct_supp[i] = tl.load(lo_distinct_supp_ptr + found_idx)
                late_distinct_supp[i] = tl.load(lo_late_distinct_supp_ptr + found_idx)
    
    # Apply filter logic and aggregate
    keep = (
        mask
        & (l1_late == 1)
        & (distinct_supp >= 2)
        & (late_distinct_supp <= 1)
        & (supp_ids >= 0)
    )
    
    sel_supp = tl.where(keep, supp_ids, -1)
    
    # Atomic add to output array
    for i in range(BLOCK_SIZE):
        if keep[i]:
            s_idx = sel_supp[i]
            if s_idx >= 0 and s_idx < num_suppliers:
                tl.atomic_add(out_ptr + s_idx, 1)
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


def _launch_q21_fused(
    l1_orderkey: torch.Tensor,
    l1_suppkey: torch.Tensor,
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    """
    Launch fused Triton kernel to filter and aggregate supplier counts.
    
    This kernel processes all l1 rows in parallel:
      - For each row, binary-searches the orderkey in lo_orderkeys
      - Applies filter predicates (late, exists_other, not_exists_other_late, valid_supp_id)
      - Atomically increments the count for the selected supplier
    
    Returns: counts tensor of shape (num_suppliers,) with aggregated counts.
    """
    n = l1_orderkey.numel()
    out = torch.zeros(num_suppliers, dtype=torch.int64, device=l1_orderkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q21_fused_filter_agg[grid](
        l1_orderkey,
        l1_suppkey,
        l1_late,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        out,
        n,
        num_suppliers,
    )
    
    return out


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
    Core query logic: filter and aggregate via fused Triton kernel.
    
    Returns:
      (supp_idx_t, counts_t): supplier indices and their counts.
    """
    counts_t = _launch_q21_fused(
        l1_orderkey,
        l1_suppkey,
        l1_late,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        num_suppliers,
    )
    
    supp_idx_t = torch.arange(num_suppliers, device=counts_t.device, dtype=torch.int64)
    return supp_idx_t, counts_t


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
      4. Triton (fused kernel): for each l1 row, apply filter predicates and aggregate counts
         - Single pass over l1 rows
         - Binary search per row to look up per-orderkey statistics
         - Atomic add to supplier count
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

    # Run fused Triton kernel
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
