import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import pandas as pd
import triton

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
def _q4_kernel(
    orderkey_ptr,
    orderdate_ptr,
    priority_ptr,
    exists_mask_ptr,
    date_lo,
    date_hi,
    out_ptr,
    n_elements,
    num_priorities: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q4: filter orders by date + EXISTS, aggregate by priority.
    
    Memory-bound optimization: single pass through orders table instead of multiple
    filter/project passes. Reduces HBM traffic by computing date filter + EXISTS check
    + priority accumulation in one kernel launch.
    
    Args:
        orderkey_ptr: order keys (int64)
        orderdate_ptr: order dates as epoch days (int32)
        priority_ptr: priority codes (int32, 0 to num_priorities-1)
        exists_mask_ptr: precomputed EXISTS mask (int8, 1 if order has qualifying lineitem)
        date_lo: inclusive lower date bound (epoch days)
        date_hi: exclusive upper date bound (epoch days)
        out_ptr: output counts per priority (int64, size=num_priorities)
        n_elements: number of order rows
        num_priorities: number of priority categories
        BLOCK_SIZE: threads per block
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load order date and exists mask (cheap columns, always loaded)
    orderdate = tl.load(orderdate_ptr + offs, mask=mask, other=date_hi)
    exists = tl.load(exists_mask_ptr + offs, mask=mask, other=0)
    
    # Compute filter: date range AND exists
    date_ok = (orderdate >= date_lo) & (orderdate < date_hi)
    keep = mask & date_ok & (exists == 1)
    
    # Load priority only for rows that pass filter (conditional load saves bandwidth)
    priority = tl.load(priority_ptr + offs, mask=keep, other=num_priorities)
    
    # Accumulate counts per priority using atomics
    # Each thread block contributes to global counts
    for p in tl.static_range(num_priorities):
        is_p = (priority == p)
        tl.atomic_add(out_ptr + p, tl.sum(is_p.to(tl.int64)))
'''


def _load_kernels():
    """
    Load Triton kernels from temporary on-disk file.
    
    Required because Triton JIT needs real file paths for compilation.
    Validator executes module from temp file, so @triton.jit must be in separate file.
    """
    tmpdir = tempfile.mkdtemp(prefix="q4_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q4_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()


def _launch_q4(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_priority_codes: torch.Tensor,
    exists_mask: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> torch.Tensor:
    """
    Launch fused Triton kernel for Q4 order scanning and priority aggregation.
    
    GPU: Single Triton kernel pass through orders table.
    - Loads date + exists mask for all rows
    - Conditionally loads priority for qualifying rows
    - Atomically accumulates counts per priority bucket
    
    Faster than reference: eliminates intermediate filtered tensors
    (filt_orderkey, filt_priority, final_priority), reducing HBM traffic.
    """
    n = o_orderkey.numel()
    out = torch.zeros(num_priorities, dtype=torch.int64, device=o_orderkey.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q4_kernel[grid](
        o_orderkey,
        o_orderdate_days,
        o_priority_codes,
        exists_mask,
        date_lo_days,
        date_hi_days,
        out,
        n,
        num_priorities,
    )
    return out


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
    Core query logic: filter orders by date + EXISTS, count by priority.
    
    GPU execution:
    - Lineitem preprocessing (PyTorch): filter commit<receipt, get unique order keys
    - EXISTS mask (PyTorch): isin check for each order
    - Order scan + aggregation (Triton): fused date filter + exists check + priority count
    
    Why faster than reference:
    - Reference: 3+ tensor passes (filter orders, filter lineitem, isin, bincount)
    - This: 1 Triton kernel pass through orders after precomputing exists mask
    - Reduces intermediate tensor allocations and HBM round-trips
    """
    # Preprocess lineitem: get unique order keys with commit < receipt
    line_mask = l_commitdate_days < l_receiptdate_days
    qualifying_l_orderkey = l_orderkey[line_mask]
    unique_keys = torch.unique(qualifying_l_orderkey)
    
    # Precompute EXISTS mask for orders (which orders have qualifying lineitems)
    exists_mask = torch.isin(o_orderkey, unique_keys).to(torch.int8)
    
    # Fused Triton kernel: date filter + exists check + priority aggregation
    counts = _launch_q4(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        exists_mask,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )
    
    priority_ids = torch.arange(num_priorities, device=counts.device, dtype=torch.int64)
    
    # Keep only non-zero groups (match reference behavior)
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
              WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate
          )
        GROUP BY o_orderpriority
        ORDER BY o_orderpriority;
    
    Description:
        TPC-H Q4 - Counts orders per priority within a date range where at least one
        lineitem shipped late (commit before receipt).
        
        cuDF: Table I/O, categorical encoding for priority strings.
        PyTorch: Lineitem filtering, unique order keys, EXISTS mask computation.
        Triton: Fused kernel for order scanning - date filter + EXISTS check + priority
        aggregation in single pass. Reduces memory traffic vs reference's multiple
        filter/project passes.
    
    Params:
        tables (dict[str, cudf.DataFrame]): Input tables with "orders" and "lineitem".
        date_lo (str): Inclusive lower bound for o_orderdate (YYYY-MM-DD format).
        date_hi (str): Exclusive upper bound for o_orderdate (YYYY-MM-DD format).
    
    Returns:
        cudf.DataFrame: Columns [o_orderpriority, order_count], sorted by priority.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # Convert date bounds to epoch days (int32)
    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode o_orderpriority as categorical for GPU-friendly integer codes
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # Transfer order columns to GPU tensors
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    # Transfer lineitem columns to GPU tensors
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

    # Map priority codes back to string labels
    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    # Build result DataFrame
    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t.cpu(),
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
