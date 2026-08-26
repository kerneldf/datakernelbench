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
def _q4_kernel(
    priority_ptr,
    filter_mask_ptr,
    counts_ptr,
    n_elements,
    num_priorities: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for TPC-H Q4 priority counting.
    
    Assumes filter_mask already combines date range + EXISTS check.
    Each block accumulates local counts, then atomically adds to global.
    
    num_priorities must be compile-time constant (typically 5 for TPC-H).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load priority codes and filter mask
    priority = tl.load(priority_ptr + offs, mask=mask, other=0)
    keep = tl.load(filter_mask_ptr + offs, mask=mask, other=0)
    
    # Initialize local accumulators for each priority bucket
    # Using manual accumulation since num_priorities is constexpr
    acc0 = tl.zeros([1], dtype=tl.int64)
    acc1 = tl.zeros([1], dtype=tl.int64)
    acc2 = tl.zeros([1], dtype=tl.int64)
    acc3 = tl.zeros([1], dtype=tl.int64)
    acc4 = tl.zeros([1], dtype=tl.int64)
    
    # Accumulate counts per priority for rows passing filter
    for i in range(BLOCK_SIZE):
        if mask[i] and keep[i]:
            p = priority[i]
            if p == 0:
                acc0 += 1
            elif p == 1:
                acc1 += 1
            elif p == 2:
                acc2 += 1
            elif p == 3:
                acc3 += 1
            elif p == 4:
                acc4 += 1
    
    # Atomic add block results to global counts
    if acc0[0] > 0:
        tl.atomic_add(counts_ptr + 0, acc0[0], sem="relaxed")
    if acc1[0] > 0:
        tl.atomic_add(counts_ptr + 1, acc1[0], sem="relaxed")
    if acc2[0] > 0:
        tl.atomic_add(counts_ptr + 2, acc2[0], sem="relaxed")
    if acc3[0] > 0:
        tl.atomic_add(counts_ptr + 3, acc3[0], sem="relaxed")
    if acc4[0] > 0:
        tl.atomic_add(counts_ptr + 4, acc4[0], sem="relaxed")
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
    - Host: Compute combined filter mask (date range + EXISTS)
    - Triton: Single-pass priority counting with block reduction
    
    Why faster than reference:
    - Single Triton kernel for counting vs torch.bincount
    - Block-level accumulation reduces atomic contention
    - Combined filter mask avoids intermediate tensor allocations
    - Larger block sizes optimized for H100 memory bandwidth
    """
    n_elements = o_orderkey.numel()
    
    # Step 1: Filter orders by date range
    date_mask = (o_orderdate_days >= date_lo_days) & (o_orderdate_days < date_hi_days)
    
    # Step 2: Filter lineitem and get unique qualifying orderkeys
    line_mask = l_commitdate_days < l_receiptdate_days
    qualifying_l_orderkey = l_orderkey[line_mask]
    unique_keys = torch.unique(qualifying_l_orderkey)
    
    # Step 3: EXISTS check
    exists_mask = torch.isin(o_orderkey, unique_keys)
    
    # Step 4: Combine masks (both conditions must be true)
    filter_mask = (date_mask & exists_mask).to(torch.int32)
    
    # Step 5: Launch Triton kernel for priority counting
    counts = torch.zeros(num_priorities, dtype=torch.int64, device=o_orderkey.device)
    
    n_filtered = filter_mask.sum().item()
    if n_filtered > 0:
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
        _K._q4_kernel[grid](
            o_orderpriority_codes,
            filter_mask,
            counts,
            n_elements,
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
        - Torch: Compute combined filter mask (date + EXISTS)
        - Triton: Single-pass priority counting with block-level reduction
        - Why faster: Block accumulation reduces atomic contention,
          combined mask avoids intermediate tensors, optimized for H100 bandwidth
    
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
