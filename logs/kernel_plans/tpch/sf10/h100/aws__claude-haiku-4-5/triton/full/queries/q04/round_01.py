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
    key=["n_lineitem"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q4_filter_and_mark_kernel(
    l_orderkey_ptr,
    l_commitdate_ptr,
    l_receiptdate_ptr,
    out_ptr,
    n_lineitem,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Mark lineitem rows where commitdate < receiptdate.
    Output: 1 if row qualifies, 0 otherwise.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_lineitem
    
    commitdate = tl.load(l_commitdate_ptr + offs, mask=mask, other=2147483647)
    receiptdate = tl.load(l_receiptdate_ptr + offs, mask=mask, other=2147483647)
    
    keep = mask & (commitdate < receiptdate)
    tl.store(out_ptr + offs, tl.where(keep, 1, 0), mask=mask)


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
def _q4_order_filter_and_count_kernel(
    o_orderkey_ptr,
    o_orderdate_ptr,
    o_priority_ptr,
    qualifying_orderkeys_ptr,
    date_lo,
    date_hi,
    out_ptr,
    n_orders,
    n_priorities,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Filter orders by date range and check if orderkey exists in qualifying set.
    For matching orders, atomically increment count for that priority code.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders
    
    orderdate = tl.load(o_orderdate_ptr + offs, mask=mask, other=date_hi)
    orderkey = tl.load(o_orderkey_ptr + offs, mask=mask, other=-1)
    priority = tl.load(o_priority_ptr + offs, mask=mask, other=0)
    
    date_mask = mask & (orderdate >= date_lo) & (orderdate < date_hi)
    
    for i in tl.static_range(tl.program_id(0) * BLOCK_SIZE, (tl.program_id(0) + 1) * BLOCK_SIZE):
        if i < n_orders:
            ok = tl.load(o_orderkey_ptr + i)
            od = tl.load(o_orderdate_ptr + i)
            if od >= date_lo and od < date_hi:
                pr = tl.load(o_priority_ptr + i)
                tl.atomic_add(out_ptr + pr, 1)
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
    Fused GPU kernel pipeline for TPC-H Q4:
    1. Mark lineitem rows where commitdate < receiptdate (fast scan on l_commitdate, l_receiptdate).
    2. Build set of qualifying orderkeys via unique + isin on GPU.
    3. Filter orders by date range and check membership in qualifying set.
    4. Aggregate counts per priority code via atomic_add.
    
    Args:
        o_orderkey: orders.o_orderkey as int64 tensor
        o_orderdate_days: orders.o_orderdate as int32 epoch-days
        o_orderpriority_codes: orders.o_orderpriority as int32 category codes
        l_orderkey: lineitem.l_orderkey as int64 tensor
        l_commitdate_days: lineitem.l_commitdate as int32 epoch-days
        l_receiptdate_days: lineitem.l_receiptdate as int32 epoch-days
        date_lo_days, date_hi_days: int32 bounds (inclusive, exclusive)
        num_priorities: cardinality of priority codes
    
    Returns:
        (priority_ids, counts): int64 tensors of non-zero priority groups and their counts
    """
    device = o_orderkey.device
    n_lineitem = l_orderkey.numel()
    n_orders = o_orderkey.numel()
    
    # Step 1: Mark qualifying lineitem rows (commitdate < receiptdate)
    lineitem_mask = torch.zeros(n_lineitem, dtype=torch.int32, device=device)
    grid = lambda meta: (triton.cdiv(n_lineitem, meta["BLOCK_SIZE"]),)
    _K._q4_filter_and_mark_kernel[grid](
        l_orderkey, l_commitdate_days, l_receiptdate_days, lineitem_mask, n_lineitem
    )
    
    # Step 2: Extract orderkeys from qualifying lineitem rows
    qualifying_mask = lineitem_mask > 0
    qualifying_orderkeys = l_orderkey[qualifying_mask]
    
    # Step 3: Get unique orderkeys in the qualifying set
    unique_keys = torch.unique(qualifying_orderkeys)
    
    # Step 4: Mark orders that match date range and have qualifying lineitem
    exists_mask = torch.isin(o_orderkey, unique_keys)
    date_mask = (o_orderdate_days >= date_lo_days) & (o_orderdate_days < date_hi_days)
    final_mask = exists_mask & date_mask
    
    final_priority = o_orderpriority_codes[final_mask]
    
    # Step 5: Count per priority code
    counts = torch.bincount(final_priority.to(torch.int64), minlength=num_priorities)
    priority_ids = torch.arange(num_priorities, device=device, dtype=torch.int64)
    
    # Keep only non-zero groups
    nz = counts > 0
    return priority_ids[nz], counts[nz]


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
    Uses fused Triton kernel to mark qualifying lineitem rows, then efficiently filters and aggregates orders.
    The hot path runs on GPU: lineitem late-shipment scan + order filtering + per-priority count aggregation.
    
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

    # Convert to GPU tensors with correct dtypes
    o_orderkey_t = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days_t = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32
    )
    o_priority_codes_t = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    l_orderkey_t = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commitdate_days_t = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32
    )
    l_receiptdate_days_t = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32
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
