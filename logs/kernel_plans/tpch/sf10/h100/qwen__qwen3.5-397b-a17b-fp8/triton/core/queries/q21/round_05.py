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
    l1_late_ptr,
    supp_ids_ptr,
    idx_ptr,
    lo_distinct_supp_ptr,
    lo_late_distinct_supp_ptr,
    counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q21 hot path.
    
    For each l1 row:
    1. Load l1_late, supp_id, and lookup index
    2. Load per-orderkey stats (distinct_supp, late_distinct_supp)
    3. Compute filter: l1_late AND exists_other AND not_exists_other_late AND valid_supp
    4. Atomic add to counts[supp_id] for matching rows
    
    Fusion benefit: Single pass through l1 data instead of multiple tensor ops.
    Eliminates intermediate boolean tensors and reduces HBM traffic.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    
    # Process elements in this block using scalar loop for atomic ops
    for i in range(BLOCK_SIZE):
        idx = block_start + i
        # Use conditional to skip OOB elements (no return inside loop)
        if idx < n_elements:
            # Load scalar values for this element
            l1_late = tl.load(l1_late_ptr + idx)
            supp_id = tl.load(supp_ids_ptr + idx)
            lookup_idx = tl.load(idx_ptr + idx)
            
            # Load per-orderkey stats via lookup index
            distinct_supp = tl.load(lo_distinct_supp_ptr + lookup_idx)
            late_distinct_supp = tl.load(lo_late_distinct_supp_ptr + lookup_idx)
            
            # Compute filter conditions (matching reference _query_core logic)
            # EXISTS: another supplier exists for this order (distinct_supp >= 2)
            exists_other = distinct_supp >= 2
            
            # NOT EXISTS: no other supplier has late receipt
            # Since l1 is late, late_distinct_supp <= 1 means only l1 is late
            not_exists_other_late = late_distinct_supp <= 1
            
            # Valid supplier ID
            valid_supp = supp_id >= 0
            
            # Combined condition (all must be true)
            keep = l1_late & exists_other & not_exists_other_late & valid_supp
            
            # Atomic add if row passes filter
            if keep:
                tl.atomic_add(counts_ptr + supp_id, 1)
'''


def _load_kernels():
    """
    Load Triton kernels from a temporary file.
    
    Triton requires @triton.jit functions to be defined in a real Python file
    on disk. This function writes the kernel source to a temp file and imports it.
    """
    tmpdir = tempfile.mkdtemp(prefix="q21_triton_")
    path = os.path.join(tmpdir, "_q21_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q21_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Load kernels at module import time
_K = _load_kernels()


def _launch_q21(
    l1_late: torch.Tensor,
    supp_ids: torch.Tensor,
    idx: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> torch.Tensor:
    """
    Launch the fused Q21 Triton kernel.
    
    Args:
        l1_late: Boolean tensor indicating if l1 receiptdate > commitdate
        supp_ids: Supplier index for each l1 row (-1 if not in target nation)
        idx: Pre-computed searchsorted indices into lo_orderkeys
        lo_distinct_supp: Distinct supplier count per orderkey
        lo_late_distinct_supp: Distinct late supplier count per orderkey
        num_suppliers: Total number of suppliers in target nation
    
    Returns:
        counts: Tensor of shape (num_suppliers,) with count per supplier
    """
    n = l1_late.numel()
    
    # Output tensor: count per supplier, initialized to zero
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=l1_late.device)
    
    # Ensure tensors are contiguous for efficient access
    l1_late = l1_late.contiguous()
    supp_ids = supp_ids.contiguous()
    idx = idx.contiguous()
    lo_distinct_supp = lo_distinct_supp.contiguous()
    lo_late_distinct_supp = lo_late_distinct_supp.contiguous()
    
    # Grid: one program per block of elements
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    # Launch kernel
    _K._q21_kernel[grid](
        l1_late,
        supp_ids,
        idx,
        lo_distinct_supp,
        lo_late_distinct_supp,
        counts,
        n,
    )
    
    return counts


def _query_core(
    l1_orderkey: torch.Tensor,
    l1_suppkey: torch.Tensor,
    l1_late: torch.Tensor,  # bool: receiptdate > commitdate
    supp_ids: torch.Tensor,  # per-l1 row: supplier index (into s_name list) or -1
    # Aggregated per-orderkey stats from full lineitem (l2/l3 semantics)
    lo_orderkeys: torch.Tensor,        # unique orderkeys sorted
    lo_distinct_supp: torch.Tensor,    # number of distinct suppliers per orderkey
    lo_late_distinct_supp: torch.Tensor,  # number of distinct suppliers with late receipt per orderkey
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU-accelerated core computation for TPC-H Q21.
    
    This function replaces the reference eager PyTorch implementation with a
    fused Triton kernel. The optimization fuses:
    1. Per-row filter condition evaluation (l1_late, exists_other, not_exists_other_late)
    2. Supplier count accumulation (scatter_add equivalent)
    
    Benefits over reference:
    - Single kernel launch instead of multiple tensor operations
    - No intermediate boolean mask tensors allocated
    - Reduced HBM traffic through fused load-compute-store
    - Autotuned block sizes for H100 memory bandwidth optimization
    
    Args:
        l1_orderkey: Order keys for l1 rows (used for searchsorted lookup)
        l1_suppkey: Supplier keys for l1 rows (not used directly, kept for API compat)
        l1_late: Boolean tensor, True if receiptdate > commitdate
        supp_ids: Supplier index (0..num_suppliers-1) or -1 if not in target nation
        lo_orderkeys: Sorted unique orderkeys from full lineitem aggregation
        lo_distinct_supp: Distinct supplier count per orderkey
        lo_late_distinct_supp: Distinct late supplier count per orderkey
        num_suppliers: Number of suppliers in the target nation
    
    Returns:
        Tuple of (supplier_indices, counts):
        - supplier_indices: arange(num_suppliers) for API compatibility
        - counts: Count of qualifying orders per supplier
    """
    # Pre-compute searchsorted indices on host (efficient in PyTorch)
    # This maps each l1 row to its position in the aggregated stats
    idx = torch.searchsorted(lo_orderkeys, l1_orderkey)
    
    # Launch fused Triton kernel for filter + count accumulation
    counts = _launch_q21(
        l1_late=l1_late,
        supp_ids=supp_ids,
        idx=idx,
        lo_distinct_supp=lo_distinct_supp,
        lo_late_distinct_supp=lo_late_distinct_supp,
        num_suppliers=num_suppliers,
    )
    
    # Return supplier indices and counts (matching reference API)
    return torch.arange(num_suppliers, device=counts.device), counts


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
