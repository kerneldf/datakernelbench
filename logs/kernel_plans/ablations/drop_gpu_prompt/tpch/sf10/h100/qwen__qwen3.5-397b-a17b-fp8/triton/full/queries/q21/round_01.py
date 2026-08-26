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
    late_ptr, distinct_ptr, late_distinct_ptr, supp_id_ptr,
    counts_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load data
    # late is bool (tl.int1)
    late = tl.load(late_ptr + offs, mask=mask, other=False)
    # distinct is int32
    distinct = tl.load(distinct_ptr + offs, mask=mask, other=0)
    # late_distinct is int32
    late_distinct = tl.load(late_distinct_ptr + offs, mask=mask, other=0)
    # supp_id is int32
    supp_id = tl.load(supp_id_ptr + offs, mask=mask, other=0)
    
    # Logic:
    # 1. l1 is late (late == True)
    # 2. EXISTS other supplier (distinct >= 2)
    # 3. NOT EXISTS other late supplier (late_distinct <= 1)
    #    (Since l1 is late, if total late is 1, l1 is the only one)
    cond = late & (distinct >= 2) & (late_distinct <= 1)
    
    final_mask = mask & cond
    
    # Atomic add to counts[supp_id]
    # counts_ptr is int64*, supp_id is int32
    tl.atomic_add(counts_ptr + supp_id, 1, mask=final_mask)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q21_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    Description:
        Optimized pipeline using cuDF for joins/aggregates and a fused Triton kernel for the final filter/count.
        1. cuDF: Filters nation/supplier/orders. Computes per-order stats (distinct suppliers, late distinct suppliers).
        2. cuDF: Merges stats into lineitem candidates (replaces torch.searchsorted).
        3. Triton: Fused pass to apply conditions and atomic_add to supplier counts.
        4. cuDF: Formats and sorts result.
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables.
        nation_name (str): Nation name filter.
        orderstatus (str): Order status filter.
    """
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    # 1. Filter Nation -> Supplier
    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    # Sort by name to ensure deterministic supp_id mapping matching reference
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    # 2. Filter Orders
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # 3. Lineitem + Orders (for stats and candidates)
    # We need lineitem joined with orders to filter by orderstatus
    li_orders = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        orders_f, left_on="l_orderkey", right_on="o_orderkey"
    )
    
    # 4. Compute Per-Order Stats (agg)
    li_orders["late"] = (li_orders["l_receiptdate"] > li_orders["l_commitdate"]).astype("int8")
    
    # distinct_supp per orderkey
    distinct_supp = (
        li_orders[["l_orderkey", "l_suppkey"]]
        .drop_duplicates()
        .groupby("l_orderkey")
        .size()
        .reset_index()
    )
    distinct_supp.columns = ["l_orderkey", "distinct_supp"]
    distinct_supp["distinct_supp"] = distinct_supp["distinct_supp"].astype("int32")

    # late_distinct_supp per orderkey
    late_rows = li_orders[li_orders["late"] == 1][["l_orderkey", "l_suppkey"]].drop_duplicates()
    late_distinct = late_rows.groupby("l_orderkey").size().reset_index()
    late_distinct.columns = ["l_orderkey", "late_distinct_supp"]
    late_distinct["late_distinct_supp"] = late_distinct["late_distinct_supp"].astype("int32")

    # Merge stats
    agg = distinct_supp.merge(late_distinct, on="l_orderkey", how="left")
    agg["late_distinct_supp"] = agg["late_distinct_supp"].fillna(0).astype("int32")
    # Sort agg for potential cache locality, though merge handles it
    agg = agg.sort_values("l_orderkey").reset_index(drop=True)

    # 5. Build l1 Candidates (Lineitem + Supplier + Order Stats)
    # Join li_orders with supp_n to filter by nation and get supp_id
    l1 = li_orders.merge(supp_n, left_on="l_suppkey", right_on="s_suppkey")
    
    # Merge order stats into l1
    # This replaces torch.searchsorted in the reference
    l1 = l1.merge(agg, on="l_orderkey", how="inner")
    
    # Select only needed columns to minimize HBM traffic
    l1 = l1[["late", "distinct_supp", "late_distinct_supp", "supp_id"]]
    
    # Prepare tensors
    # late is int8 from cuDF, convert to bool to match reference semantics
    l1_late_t = torch.as_tensor(l1["late"].to_cupy(), dtype=torch.bool)
    l1_distinct_t = torch.as_tensor(l1["distinct_supp"].to_cupy(), dtype=torch.int32)
    l1_late_distinct_t = torch.as_tensor(l1["late_distinct_supp"].to_cupy(), dtype=torch.int32)
    l1_supp_id_t = torch.as_tensor(l1["supp_id"].to_cupy(), dtype=torch.int32)
    
    num_suppliers = len(supp_n)
    counts_t = torch.zeros(num_suppliers, dtype=torch.int64, device=l1_supp_id_t.device)
    
    n_elements = l1_supp_id_t.numel()
    
    if n_elements > 0:
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
        _K._q21_kernel[grid](
            l1_late_t, l1_distinct_t, l1_late_distinct_t, l1_supp_id_t,
            counts_t, n_elements,
        )
    
    # 6. Post-processing
    # Map counts back to s_name
    # supp_n is sorted by s_name. counts_t index corresponds to supp_n row index.
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"],
        "numwait": cudf.Series(counts_t.to_cupy()),
    })
    
    # Filter > 0, Sort, Limit
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    
    return result
