import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
import cudf
import pandas as pd


# Triton kernel source for Q4: fused filter + semi-join EXISTS + groupby count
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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q4_filter_count_kernel(
    orderkey_ptr, orderdate_ptr, priority_ptr,
    late_orders_ptr, late_orders_len,
    date_lo, date_hi, num_priorities,
    out_ptr, n_orders,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused kernel: filter orders by date, check EXISTS via sorted binary search, count by priority."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    # Load order data
    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=0)
    orderdate = tl.load(orderdate_ptr + offs, mask=mask, other=date_hi)
    priority = tl.load(priority_ptr + offs, mask=mask, other=num_priorities)

    # Predicate 1: date range filter
    in_date_range = (orderdate >= date_lo) & (orderdate < date_hi)

    # Predicate 2: EXISTS check via binary search in sorted late_orders
    # Binary search for orderkey in late_orders_ptr[0:late_orders_len]
    lo = 0
    hi = late_orders_len
    found = 0
    
    # 16 iterations covers 2^16 = 65536 elements (more than enough for late orders)
    for _ in tl.static_range(16):
        # Check if range is valid
        valid_range = hi > lo
        # Compute mid only when range is valid
        mid = (lo + hi) // 2
        # Safe load with bounds check
        in_bounds = (mid >= 0) & (mid < late_orders_len)
        mid_val = tl.load(late_orders_ptr + mid, mask=in_bounds, other=0)
        
        # Compare - only meaningful if in_bounds
        eq = (orderkey == mid_val) & in_bounds
        lt = (orderkey < mid_val) & in_bounds & ~eq
        
        # Update found or bounds
        found = found | eq
        hi = tl.where(lt & ~eq & valid_range, mid, hi)
        lo = tl.where(~lt & ~eq & valid_range & (mid < hi - 1), mid + 1, lo)

    final_keep = in_date_range & found

    # Count by priority using atomic_add
    # Iterate through possible priorities and add conditionally
    # num_priorities is at most 5 for this query, so 32 iterations is fine
    for prio in tl.static_range(32):
        # Only count if priority matches and final_keep is true
        # When prio >= num_priorities, priority will never equal prio (priority has other=num_priorities)
        count_this = (final_keep & (priority == prio)).to(tl.int32)
        tl.atomic_add(out_ptr + prio, count_this)
'''


def _load_kernels():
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


def _get_late_order_keys(
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
) -> torch.Tensor:
    """Filter lineitems where commit < receipt, return sorted unique orderkeys."""
    # Filter: l_commitdate < l_receiptdate
    mask = l_commitdate_days < l_receiptdate_days
    late_orderkeys = l_orderkey[mask]
    # Unique and sort for binary search
    unique_late = torch.unique(late_orderkeys)
    return torch.sort(unique_late)[0]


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
    Core query logic: filter orders by date, EXISTS check via late order keys,
    count by priority.
    
    This replaces the reference's torch.isin approach with a fused Triton kernel
    that does filter + semi-join + aggregate in one pass (after unique keys prep).
    """
    # Phase 1: Get late order keys (commit < receipt) - sorted for binary search
    late_orders = _get_late_order_keys(l_orderkey, l_commitdate_days, l_receiptdate_days)
    late_orders_len = late_orders.numel()
    
    n_orders = o_orderkey.numel()
    
    # Output: count per priority
    out = torch.zeros(num_priorities, dtype=torch.int64, device=o_orderkey.device)
    
    # Grid: enough blocks to cover all orders
    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    
    # Launch fused kernel
    _K._q4_filter_count_kernel[grid](
        o_orderkey, o_orderdate_days, o_orderpriority_codes,
        late_orders, late_orders_len,
        date_lo_days, date_hi_days, num_priorities,
        out, n_orders,
    )
    
    # Get non-zero counts
    nz = out > 0
    priority_ids = torch.arange(num_priorities, device=out.device, dtype=torch.int64)
    return priority_ids[nz], out[nz]


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
    
    Implementation:
    - cuDF: date conversion, categorical encoding of priority
    - Triton: fused filter + semi-join EXISTS check via binary search + groupby count
    
    The kernel fuses three operations:
    1. Filter orders by date range
    2. EXISTS check (binary search in sorted late-order-keys array)
    3. Count by priority (atomic increment)
    
    This reduces memory traffic compared to reference's separate torch.isin() pass.
    
    Params:
        date_lo (str): inclusive lower bound for o_orderdate.
        date_hi (str): exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode o_orderpriority as categorical for groupby on GPU
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes  # int codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # Convert to tensors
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
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
