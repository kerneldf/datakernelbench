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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q21_scan_kernel(
    l1_orderkey_ptr,
    l1_suppkey_ptr,
    l1_late_ptr,
    supp_ids_ptr,
    lo_orderkeys_ptr,
    lo_distinct_supp_ptr,
    lo_late_distinct_supp_ptr,
    lo_size,
    out_ptr,
    n_elements,
    num_suppliers,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused scan + filter + searchsorted + condition check + scatter_add.
    
    For each l1 row:
      1. Load orderkey, suppkey, late, supp_id
      2. Searchsorted into lo_orderkeys to find index
      3. Load per-orderkey stats (distinct_supp, late_distinct_supp)
      4. Evaluate filter: late & exists_other & not_exists_other_late & supp_id >= 0
      5. Scatter_add count to out[supp_id]
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load l1 row data
    l1_orderkey = tl.load(l1_orderkey_ptr + offs, mask=mask, other=0)
    l1_late = tl.load(l1_late_ptr + offs, mask=mask, other=0)
    supp_id = tl.load(supp_ids_ptr + offs, mask=mask, other=-1)
    
    # Searchsorted: binary search in lo_orderkeys for l1_orderkey
    # We'll do a simple scalar binary search per lane (with some unrolling)
    idx = _binary_search(l1_orderkey, lo_orderkeys_ptr, lo_size)
    
    # Load per-orderkey aggregates
    distinct_supp = tl.load(lo_distinct_supp_ptr + idx, mask=mask, other=0)
    late_distinct_supp = tl.load(lo_late_distinct_supp_ptr + idx, mask=mask, other=0)
    
    # Filter conditions
    exists_other = distinct_supp >= 2
    not_exists_other_late = late_distinct_supp <= 1
    keep = mask & l1_late & exists_other & not_exists_other_late & (supp_id >= 0)
    
    # Scatter_add: for each kept row, increment out[supp_id] by 1
    supp_id_safe = tl.where(keep, supp_id, 0)
    tl.atomic_add(out_ptr + supp_id_safe, tl.cast(keep, tl.int64))

@triton.jit
def _binary_search(
    key,
    sorted_array_ptr,
    array_size,
) -> tl.int64:
    """
    Scalar binary search in sorted array.
    Returns index where key would be inserted (or exact match index).
    Works per-lane; uses tl.load for reads.
    """
    left = tl.int64(0)
    right = tl.int64(array_size)
    
    # Unroll loop ~20 times (log2(1M) ~ 20)
    for _ in tl.static_range(25):
        if_break = left >= right
        if if_break:
            break
        mid = (left + right) >> tl.int64(1)
        mid_val = tl.load(sorted_array_ptr + mid)
        left = tl.where(mid_val <= key, mid + tl.int64(1), left)
        right = tl.where(mid_val <= key, right, mid)
    
    return left - tl.int64(1)
'''

def _load_kernels():
    """Load Triton kernels from source string."""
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

def _launch_q21_scan(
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
    Launch fused scan kernel for Q21.
    
    Returns:
      counts: [num_suppliers] int64 tensor with supplier counts.
    """
    n = l1_orderkey.numel()
    lo_size = lo_orderkeys.numel()
    
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=l1_orderkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q21_scan_kernel[grid](
        l1_orderkey,
        l1_suppkey,
        l1_late,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        lo_size,
        counts,
        n,
        num_suppliers,
    )
    
    return counts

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
    Optimized Q21 core: fused scan + searchsorted + filter + scatter_add via Triton.
    
    **What runs where:**
      - Triton kernel: per-l1-row scan with inline binary search, predicate eval, atomic scatter.
      - Avoids multiple cuDF passes and Python loops.
    
    **Why faster:**
      - Single GPU kernel launch for filter + lookup + count, vs multiple eager passes.
      - Coalesced HBM loads; searchsorted done in registers per lane.
      - Fewer Python round-trips and temporary tensors.
    
    Args:
      l1_orderkey, l1_suppkey, l1_late: per-l1-row l1 table columns (int64, int64, bool).
      supp_ids: per-l1-row supplier index into s_name list, or -1 if not in nation (int64).
      lo_orderkeys: unique orderkeys sorted (int64).
      lo_distinct_supp: distinct suppliers per orderkey (int64).
      lo_late_distinct_supp: distinct late suppliers per orderkey (int64).
      num_suppliers: number of suppliers in nation (int).
    
    Returns:
      (supp_idx, counts): supplier indices [0..num_suppliers-1] and their wait counts.
    """
    counts = _launch_q21_scan(
        l1_orderkey,
        l1_suppkey,
        l1_late,
        supp_ids,
        lo_orderkeys,
        lo_distinct_supp,
        lo_late_distinct_supp,
        num_suppliers,
    )
    
    supp_idx = torch.arange(num_suppliers, dtype=torch.int64, device=counts.device)
    return supp_idx, counts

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
