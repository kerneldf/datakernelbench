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
    key=["n_orders"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _q4_kernel(
    orderkey_ptr,
    orderdate_ptr,
    priority_ptr,
    qual_mask_ptr,
    counts_ptr,
    date_lo,
    date_hi,
    n_orders,
    num_priorities,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q4:
    - Filter orders by date range
    - Check EXISTS mask (pre-computed from lineitem)
    - Accumulate counts by priority code
    
    Memory-bound optimization: single pass through orders data,
    predicates evaluated in registers, atomic add for global agg.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    
    # Load order data with safe OOB handling
    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    orderdate = tl.load(orderdate_ptr + offs, mask=mask, other=date_hi)
    priority = tl.load(priority_ptr + offs, mask=mask, other=0)
    qual = tl.load(qual_mask_ptr + offs, mask=mask, other=0)
    
    # Filter predicates (all must be true)
    date_ok = (orderdate >= date_lo) & (orderdate < date_hi)
    exists_ok = (qual == 1)
    keep = mask & date_ok & exists_ok
    
    # Conditional load not needed - priority already loaded
    # Atomic add to counts array indexed by priority code
    # Each lane that passes filter increments its priority bucket
    priority_val = tl.where(keep, priority, 0).to(tl.int64)
    
    # Use tl.atomic_add for each passing lane
    # Only lanes with keep=True should increment
    for i in range(BLOCK_SIZE):
        if i < n_orders:
            lane_keep = (offs[i] < n_orders) & date_ok[i] & exists_ok[i]
            if lane_keep:
                prio = priority[i]
                tl.atomic_add(counts_ptr + prio, 1, sem="relaxed")
'''

def _load_kernels():
    """Load Triton kernels from temporary on-disk file (required for @triton.jit)."""
    tmpdir = tempfile.mkdtemp(prefix="q4_triton_")
    path = os.path.join(tmpdir, "_q4_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q4_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def _compute_qualifying_orders(
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    n_orders: int,
) -> torch.Tensor:
    """
    Pre-compute which orderkeys have at least one lineitem with commitdate < receiptdate.
    Returns a boolean mask indexed by order position (after sorting orders by orderkey).
    
    This is done on host using torch operations before the fused Triton kernel.
    """
    # Filter lineitems where commitdate < receiptdate
    line_mask = l_commitdate_days < l_receiptdate_days
    qualifying_l_orderkey = l_orderkey[line_mask]
    
    # Get unique qualifying orderkeys
    unique_qual_keys = torch.unique(qualifying_l_orderkey)
    
    # For each order, check if its orderkey is in the qualifying set
    # We need to map order positions to this mask
    # Since orders may not be sorted by orderkey, we use isin
    # This creates a mask per order row
    return unique_qual_keys


def _launch_q4(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_priority_codes: torch.Tensor,
    unique_qual_keys: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> torch.Tensor:
    """
    Launch the fused Triton kernel for Q4.
    
    Fuses: date filter + EXISTS check + priority groupby count
    Single pass through orders data reduces HBM traffic vs reference.
    """
    n_orders = o_orderkey.numel()
    
    # Initialize counts array (one per priority code)
    counts = torch.zeros(num_priorities, dtype=torch.int64, device=o_orderkey.device)
    
    # Create EXISTS mask for each order
    # Check if each order's orderkey is in the qualifying set
    qual_mask = torch.isin(o_orderkey, unique_qual_keys).to(torch.int32)
    
    # Launch kernel
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._q4_kernel[grid](
        o_orderkey,
        o_orderdate_days,
        o_priority_codes,
        qual_mask,
        counts,
        date_lo_days,
        date_hi_days,
        n_orders,
        num_priorities,
    )
    
    return counts


def _query_core(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_orderpriority_codes: torch.Tensor,
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Core query logic using fused Triton kernel.
    
    GPU execution:
    - Host: Pre-compute qualifying orderkeys from lineitem (torch.isin unique)
    - Triton: Fused filter (date + EXISTS) + priority count accumulation
    
    Why faster than reference:
    - Single Triton kernel pass vs multiple torch operations
    - Predicates evaluated in registers, not intermediate tensors
    - Reduced HBM traffic through fusion
    - Atomic add directly to output buckets (no intermediate filtered tensors)
    """
    # Pre-compute qualifying orderkeys from lineitem
    unique_qual_keys = _compute_qualifying_orders(
        l_orderkey, l_commitdate_days, l_receiptdate_days, o_orderkey.numel()
    )
    
    # Launch fused kernel
    counts = _launch_q4(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        unique_qual_keys,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )
    
    # Return non-zero priority counts
    priority_ids = torch.arange(num_priorities, device=counts.device, dtype=torch.int64)
    nz = counts > 0
    return priority_ids[nz], counts[nz]


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL:
        SELECT o_orderpriority, count(*) AS order_count
        FROM orders
        WHERE o_orderdate >= CAST('1993-07-01' AS date)
          AND o_orderdate < CAST('1993-10-01' AS date)
          AND EXISTS (
              SELECT * FROM lineitem
              WHERE l_orderkey = o_orderkey
                AND l_commitdate < l_receiptdate
          )
        GROUP BY o_orderpriority
        ORDER BY o_orderpriority;
    
    Description:
        TPC-H Q4 - Counts orders per priority within a date range where at least
        one lineitem shipped late (commit before receipt).
        
        GPU Optimization (Triton fused kernel):
        - cuDF: Load tables, encode priority as categorical codes
        - Torch/Triton: Pre-compute qualifying orderkeys from lineitem, then
          fused kernel filters orders by date + EXISTS mask and accumulates
          priority counts in single pass
        - Why faster: Fusion reduces HBM traffic (memory-bound workload),
          predicates evaluated in registers, single kernel launch vs multiple
          torch operations, atomic add directly to output buckets
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables ("orders", "lineitem")
        date_lo (str): Inclusive lower bound for o_orderdate (default: "1993-07-01")
        date_hi (str): Exclusive upper bound for o_orderdate (default: "1993-10-01")
    
    Returns:
        cudf.DataFrame: Columns [o_orderpriority, order_count], sorted by priority
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert date bounds to epoch days (int32)
    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode o_orderpriority as categorical for groupby on GPU
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes  # int codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # Transfer data to GPU tensors
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_days_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receiptdate_days_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    # Execute fused query core
    priority_ids_t, counts_t = _query_core(
        o_orderkey_t,
        o_orderdate_days_t,
        o_priority_codes_t,
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    # Map codes back to priority strings and sort
    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t.cpu(),
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
