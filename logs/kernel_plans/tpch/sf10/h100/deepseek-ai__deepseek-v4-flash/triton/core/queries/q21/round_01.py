import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

_KERNEL_SOURCE = r"""
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs, "NUM_WARPS": w}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q21_kernel(
    l1_orderkey_ptr,  # int64
    l1_late_ptr,      # bool (int8)
    supp_ids_ptr,     # int64
    lo_orderkeys_ptr, # int64
    lo_distinct_supp_ptr, # int64
    lo_late_distinct_supp_ptr, # int64
    out_ptr,          # int64
    n_l1,             # int64
    num_suppliers,    # int32
    BLOCK_SIZE: tl.constexpr,
    NUM_WARPS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_l1

    # Load all l1 columns
    l1_ok = tl.load(l1_orderkey_ptr + offs, mask=mask, other=tl.int64(0))
    l1_late = tl.load(l1_late_ptr + offs, mask=mask, other=0).to(tl.int1)
    supp_id = tl.load(supp_ids_ptr + offs, mask=mask, other=tl.int64(-1))

    # Search for this orderkey in the sorted lo_orderkeys array
    # Binary search using tl.extra.cuda functions not available; do linear scan within block? 
    # Use a different approach: iterate over sorted orderkeys and jump via binary search
    # For now, we'll do a simple binary search using tl loops
    n_lo = tl.numel(lo_orderkeys_ptr)
    
    # Binary search
    lo = tl.full((BLOCK_SIZE,), 0, dtype=tl.int64)
    hi = tl.full((BLOCK_SIZE,), n_lo, dtype=tl.int64)
    # We need to handle the search separately per lane; use a loop
    # Max n_lo ~ 15M, need ~24 iterations - unroll
    # Simple approach: iterate with tl.static_range
    idx = tl.full((BLOCK_SIZE,), 0, dtype=tl.int64)
    for _ in tl.static_range(24):  # 2^24 > 16M
        mid = (lo + hi) // 2
        mid_val = tl.load(lo_orderkeys_ptr + mid, mask=mask, other=tl.int64(0))
        mid_val_lt = mid_val < l1_ok
        lo = tl.where(mid_val_lt & mask, mid + 1, lo)
        hi = tl.where(~mid_val_lt & mask, mid, hi)
    idx = lo
    
    # Clamp idx to valid range
    idx = tl.minimum(idx, n_lo - 1)
    
    # Now fetch per-orderkey stats
    distinct_supp = tl.load(lo_distinct_supp_ptr + idx, mask=mask, other=tl.int64(0))
    late_distinct_supp = tl.load(lo_late_distinct_supp_ptr + idx, mask=mask, other=tl.int64(0))
    
    # Predicates
    exists_other = distinct_supp >= 2
    not_exists_other_late = late_distinct_supp <= 1
    
    keep = mask & l1_late & exists_other & not_exists_other_late & (supp_id >= 0)
    
    # Gather valid supplier ids
    valid_supp = tl.where(keep, supp_id, tl.int64(-1))
    
    # Reduce within block: histogram using shared memory
    # Use TL atomic for simplicity - but atomic_add doesn't support scatter
    # Instead, sort and reduce within warp/warp-level histo
    
    # Since num_suppliers can be up to 100,000, we need a different approach.
    # Use a two-pass: first filter to a temp array, then scatter add.
    # For now, use atomic_add via tl.atomic_add on per-lane basis (warp-level)
    
    # Simple approach: iterate over lanes and atomic_add
    lane_id = tl.arange(0, BLOCK_SIZE) % 32
    warp_id = tl.arange(0, BLOCK_SIZE) // 32
    num_warps_in_block = BLOCK_SIZE // 32
    
    for w in tl.static_range(0, 8):  # max 8 warps per block (256 threads)
        for l in tl.static_range(0, 32):  # 32 lanes per warp
            is_this = (warp_id == w) & (lane_id == l) & keep & mask
            supp_val = tl.where(is_this, supp_id, tl.int64(-1))
            # Only one lane per warp will be active; use a trampoline
            # Since we can't easily do scatter per lane efficiently, use a temp buffer
    
    # Fallback: compute per-warp partial histogram in registers, then combine
    # Let's use a simple per-block histogram in shared memory
    
    sm_ptr = tl.shared_allocator.get_shared_memory((num_suppliers,), dtype=tl.int64)
    # Initialize shared memory
    num_sup_i32 = tl.cast(num_suppliers, tl.int32)
    tl.atomic_add(sm_ptr + tl.arange(0, BLOCK_SIZE), 0)  # just to allocate
    
    # Actually shared memory is limited; use a safer approach
    # Use warp-level atomic adds for small histograms, global for large
    
    # Simpler: use a global atomic histogram with atomic_add
    for lane_idx in tl.static_range(0, 32):
        lane_mask = (tl.arange(0, BLOCK_SIZE) % 32) == lane_idx
        is_active = keep & lane_mask & mask
        supp_val = tl.where(is_active, supp_id, tl.int64(-1))
        is_valid = is_active & (supp_val >= 0)
        tl.atomic_add(out_ptr + supp_val, tl.where(is_valid, tl.int64(1), tl.int64(0)))
"""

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
    l1_late: torch.Tensor,  # bool
    supp_ids: torch.Tensor,  # int64
    lo_orderkeys: torch.Tensor,
    lo_distinct_supp: torch.Tensor,
    lo_late_distinct_supp: torch.Tensor,
    num_suppliers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    GPU fused kernel (Triton) for the core Q21 logic.
    Inputs are 1D tensors on the same device.
    Returns (supp_idx, counts) where counts[::] >= 0.
    """
    n_l1 = l1_orderkey.numel()
    device = l1_orderkey.device
    counts = torch.zeros(num_suppliers, dtype=torch.int64, device=device)
    
    if n_l1 == 0:
        return torch.arange(num_suppliers, device=device), counts
    
    grid = lambda meta: (triton.cdiv(n_l1, meta["BLOCK_SIZE"]),)
    
    _K._q21_kernel[grid](
        l1_orderkey,
        l1_late.to(torch.int8).contiguous(),
        supp_ids.contiguous(),
        lo_orderkeys.contiguous(),
        lo_distinct_supp.contiguous(),
        lo_late_distinct_supp.contiguous(),
        counts,
        n_l1,
        num_suppliers,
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
