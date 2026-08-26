import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd

# ============================================================================
# Triton kernel source (written to disk at import time)
# ============================================================================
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
    key=["n_rows"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q21_kernel(
    supp_id_ptr,
    late_ptr,
    distinct_supp_ptr,
    late_distinct_supp_ptr,
    out_ptr,
    n_rows,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused filter + group-by-count for TPC-H Q21."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows

    # Load per‑row data
    supp_id = tl.load(supp_id_ptr + offs, mask=mask, other=-1)
    late = tl.load(late_ptr + offs, mask=mask, other=0)
    distinct_supp = tl.load(distinct_supp_ptr + offs, mask=mask, other=0)
    late_distinct_supp = tl.load(late_distinct_supp_ptr + offs, mask=mask, other=0)

    # Q21 predicate:
    #   - l1 is late (late == 1)
    #   - at least one other supplier exists (distinct_supp >= 2)
    #   - no other supplier is late (late_distinct_supp <= 1)
    #   - supp_id is valid (already filtered on host)
    keep = (late == 1) & (distinct_supp >= 2) & (late_distinct_supp <= 1)

    # Increment count for the supplier if the row satisfies the predicate
    add = tl.where(keep, 1, 0)
    add_i64 = add.to(tl.int64)
    tl.atomic_add(out_ptr + supp_id, add_i64)
'''

# -------------------------------------------------------------------------
# Load Triton kernels from the temporary file
# -------------------------------------------------------------------------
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

# ============================================================================
# Core GPU implementation (replaces the reference _query_core)
# ============================================================================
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
    Accelerated filter + group‑by‑count using a fused Triton kernel.

    The kernel evaluates the Q21 predicate (late shipment, other supplier exists,
    no other late supplier) and performs per‑supplier atomic increments in a single
    GPU pass. This avoids separate boolean masking and scatter_add_ on the host.
    """
    # -----------------------------------------------------------------
    # 1. Lookup per‑order aggregates via binary search (searchsorted)
    # -----------------------------------------------------------------
    idx = torch.searchsorted(lo_orderkeys, l1_orderkey)
    distinct_supp_row = lo_distinct_supp[idx]
    late_distinct_supp_row = lo_late_distinct_supp[idx]

    # Convert boolean late flag to 0/1 integer for the kernel
    late_int8 = l1_late.to(torch.int8)

    # -----------------------------------------------------------------
    # 2. Filter out any rows with invalid supplier id (should be rare)
    # -----------------------------------------------------------------
    valid = supp_ids >= 0
    supp_ids = supp_ids[valid]
    late_int8 = late_int8[valid]
    distinct_supp_row = distinct_supp_row[valid]
    late_distinct_supp_row = late_distinct_supp_row[valid]

    n_rows = supp_ids.shape[0]

    # -----------------------------------------------------------------
    # 3. Allocate output counts and launch the fused kernel
    # -----------------------------------------------------------------
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=l1_orderkey.device)

    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_SIZE"]),)
    _K._q21_kernel[grid](
        supp_ids,
        late_int8,
        distinct_supp_row,
        late_distinct_supp_row,
        counts,
        n_rows,
    )

    # -----------------------------------------------------------------
    # 4. Return index vector and counts (same shape as reference)
    # -----------------------------------------------------------------
    supp_idx = torch.arange(num_suppliers, dtype=torch.int64, device=counts.device)
    return supp_idx, counts


# ============================================================================
# Public query entry point (matches reference API)
# ============================================================================
def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "SAUDI ARABIA",
    orderstatus: str = "F",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q21 - Suppliers Who Kept Orders Waiting.

    Description:
        For each supplier in the given nation, count orders of status 'F' where the
        supplier's lineitem was late (receipt > commit), another supplier also shipped
        the order, and no other supplier was late on that order.  The hot path
        (filter + group‑by) is accelerated with a fused Triton kernel that evaluates
        the predicate and updates per‑supplier counts in a single GPU pass.

    Params:
        tables (dict[str, cudf.DataFrame]): Input tables (supplier, lineitem, orders, nation).
        nation_name (str): Nation name filter (default: 'SAUDI ARABIA').
        orderstatus (str): Order status filter (default: 'F').

    Returns:
        cudf.DataFrame: Columns ['s_name', 'numwait'], sorted by numwait desc, s_name asc,
                        limited to top 100 rows.
    """
    # -------------------------------------------------
    # 1. Filter nation -> supplier, create supplier id
    # -------------------------------------------------
    df_supplier = tables["supplier"]
    df_lineitem = tables["lineitem"]
    df_orders = tables["orders"]
    df_nation = tables["nation"]

    nation_f = df_nation[df_nation["n_name"] == nation_name][["n_nationkey"]]
    supp_n = df_supplier.merge(nation_f, left_on="s_nationkey", right_on="n_nationkey")
    supp_n = supp_n[["s_suppkey", "s_name"]].sort_values("s_name").reset_index(drop=True)
    supp_n["supp_id"] = cudf.Series(range(len(supp_n)), dtype="int32")

    # -------------------------------------------------
    # 2. Filter orders by status
    # -------------------------------------------------
    orders_f = df_orders[df_orders["o_orderstatus"] == orderstatus][["o_orderkey"]]

    # -------------------------------------------------
    # 3. Compute per‑order aggregates (distinct supp, distinct late supp)
    #    over all lineitems that belong to filtered orders
    # -------------------------------------------------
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

    # -------------------------------------------------
    # 4. Build l1 rows: lineitem join supplier + orders filter
    # -------------------------------------------------
    l1 = df_lineitem[["l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"]].merge(
        supp_n, left_on="l_suppkey", right_on="s_suppkey"
    )
    l1 = l1.merge(orders_f, left_on="l_orderkey", right_on="o_orderkey")
    l1["late"] = (l1["l_receiptdate"] > l1["l_commitdate"]).astype("bool")

    # -------------------------------------------------
    # 5. Convert to tensors and invoke optimized core
    # -------------------------------------------------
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

    # -------------------------------------------------
    # 6. Build result DataFrame, filter, sort, limit
    # -------------------------------------------------
    result = cudf.DataFrame({
        "s_name": supp_n["s_name"].iloc[cudf.Series(supp_idx_t)].reset_index(drop=True),
        "numwait": cudf.Series(counts_t),
    })
    result = result[result["numwait"] > 0]
    result = result.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100).reset_index(drop=True)
    return result
