import torch
import cudf
import pandas as pd
import numpy as np

# Use torch.compile on the entire core logic for automatic fusion
# Key: use mode="max-autotune" which generates the most efficient Triton kernels
# and avoids the CUDA extension compilation overhead

@torch.compile(mode="max-autotune")
def _query_core_compiled(
    l1_orderkey: torch.Tensor,
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compiled core query logic using torch.compile with max-autotune.
    
    torch.compile automatically fuses:
    - searchsorted
    - masking operations
    - scatter_add
    
    into efficient Triton kernels, reducing kernel launch overhead
    and eliminating intermediate memory allocations.
    """
    idx = torch.searchsorted(lo_orderkeys, l1_orderkey)
    
    distinct_supp = lo_distinct_supp[idx]
    late_distinct_supp = lo_late_distinct_supp[idx]
    
    exists_other = distinct_supp >= 2
    not_exists_other_late = late_distinct_supp <= 1
    
    mask = l1_late & exists_other & not_exists_other_late & (supp_ids >= 0)
    
    sel_supp = supp_ids[mask]
    ones = torch.ones_like(sel_supp)
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=sel_supp.device)
    counts.scatter_add_(0, sel_supp, ones)
    return torch.arange(num_suppliers, device=counts.device), counts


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
    Runs the core Q21 query logic using torch.compile for fusion optimization.
    
    Uses @torch.compile with max-autotune on the hot path to automatically fuse
    searchsorted, masking, indexing, and scatter_add operations into efficient
    Triton kernels, reducing kernel launch overhead and memory traffic.
    
    Args:
        l1_orderkey: order keys for supplier line items
        l1_suppkey: supplier keys (unused)
        l1_late: boolean mask for late deliveries
        supp_ids: supplier indices
        lo_orderkeys: sorted unique order keys
        lo_distinct_supp: distinct supplier counts per order key
        lo_late_distinct_supp: distinct late supplier counts per order key
        num_suppliers: number of suppliers
    
    Returns:
        Tuple of (supplier_indices, counts) tensors
    """
    return _query_core_compiled(
        l1_orderkey, l1_late, supp_ids,
        lo_orderkeys, lo_distinct_supp, lo_late_distinct_supp,
        num_suppliers
    )


def run_query(tables: dict[str, cudf.DataFrame], nation_name: str = "SAUDI ARABIA", orderstatus: str = "F") -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.
    
    Description:
    Execute the Q21 query using cuDF for data preparation and torch.compile for
    the core query logic. The cuDF portion handles joins and aggregations that
    benefit from its columnar engine, while the tensor operations use torch.compile
    with max-autotune to automatically fuse searchsorted, masking, and scatter_add
    into efficient compiled GPU kernels.
    
    This approach achieves speedup by:
    1. Using torch.compile with max-autotune for optimal kernel fusion
    2. Reducing kernel launch overhead by fusing multiple operations
    3. Eliminating intermediate memory allocations through automatic fusion
    
    Params:
        tables: dictionary of cuDF DataFrames
        nation_name: nation filter for suppliers
        orderstatus: order status filter
    
    Returns:
        cudf.DataFrame with columns s_name and numwait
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

    # --- Compute per-orderkey aggregates over FULL lineitem ---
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
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx_t.cpu())].reset_index(drop=True),
        "numwait": cudf.Series(counts_t.cpu()),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
