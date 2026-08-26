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
    reset_to_zero=["high_ptr", "low_ptr"],
)
@triton.jit
def _q12_kernel(
    shipmode_ptr,
    priority_ptr,
    l_commitdate_ptr,
    l_receiptdate_ptr,
    l_shipdate_ptr,
    receipt_lo,
    receipt_hi,
    high_ptr,
    low_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + project + group-aggregate for Q12.
    Processes lineitem rows: filters on date/shipmode, counts high/low priority by shipmode group.
    Groups: shipmode_code in {0, 1} (MAIL=0, SHIP=1).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load date columns as int32 epoch days
    l_commitdate = tl.load(l_commitdate_ptr + offs, mask=mask, other=receipt_hi)
    l_receiptdate = tl.load(l_receiptdate_ptr + offs, mask=mask, other=receipt_hi)
    l_shipdate = tl.load(l_shipdate_ptr + offs, mask=mask, other=receipt_hi)
    
    # Apply date predicates
    keep = (
        mask
        & (l_commitdate < l_receiptdate)
        & (l_shipdate < l_commitdate)
        & (l_receiptdate >= receipt_lo)
        & (l_receiptdate < receipt_hi)
    )
    
    # Load shipmode and priority only for rows that pass date filters
    shipmode = tl.load(shipmode_ptr + offs, mask=keep, other=0)
    priority = tl.load(priority_ptr + offs, mask=keep, other=0)
    
    # Expand keep mask: a row contributes if it passed all date filters
    # For each group (shipmode_code in {0, 1}), accumulate high and low counts
    # high = priority & keep, low = (1 - priority) & keep
    
    # Process group 0 (shipmode == 0)
    group0_mask = keep & (shipmode == 0)
    high_contrib_0 = tl.where(group0_mask & (priority == 1), 1, 0)
    low_contrib_0 = tl.where(group0_mask & (priority == 0), 1, 0)
    
    # Process group 1 (shipmode == 1)
    group1_mask = keep & (shipmode == 1)
    high_contrib_1 = tl.where(group1_mask & (priority == 1), 1, 0)
    low_contrib_1 = tl.where(group1_mask & (priority == 0), 1, 0)
    
    # Atomic accumulate per group
    # high_ptr[0] = count of high priority for group 0
    # high_ptr[1] = count of high priority for group 1
    # low_ptr[0] = count of low priority for group 0
    # low_ptr[1] = count of low priority for group 1
    tl.atomic_add(high_ptr, tl.sum(high_contrib_0))
    tl.atomic_add(high_ptr + 1, tl.sum(high_contrib_1))
    tl.atomic_add(low_ptr, tl.sum(low_contrib_0))
    tl.atomic_add(low_ptr + 1, tl.sum(low_contrib_1))
'''

def _load_kernels():
    """Load Triton kernels from source string."""
    tmpdir = tempfile.mkdtemp(prefix="q12_triton_")
    path = os.path.join(tmpdir, "_q12_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q12_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()


def _launch_q12(
    l_shipmode_code: torch.Tensor,
    l_priority_high: torch.Tensor,
    l_commitdate: torch.Tensor,
    l_receiptdate: torch.Tensor,
    l_shipdate: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Launch fused Q12 kernel.
    Returns: (high_counts, low_counts) tensors of shape [2].
    """
    n = l_shipmode_code.numel()
    device = l_shipmode_code.device
    
    # Output tensors for group aggregates
    high_counts = torch.zeros(2, dtype=torch.int64, device=device)
    low_counts = torch.zeros(2, dtype=torch.int64, device=device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._q12_kernel[grid](
        l_shipmode_code,
        l_priority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        receipt_lo_days,
        receipt_hi_days,
        high_counts,
        low_counts,
        n,
    )
    
    return high_counts, low_counts


def _query_core(
    l_shipmode_code: torch.Tensor,
    o_orderpriority_high: torch.Tensor,
    l_commitdate: torch.Tensor,
    l_receiptdate: torch.Tensor,
    l_shipdate: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Wrapper for Triton kernel launch.
    Returns: (group_ids, high_counts, low_counts).
    """
    high_counts, low_counts = _launch_q12(
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        receipt_lo_days,
        receipt_hi_days,
    )
    group_ids = torch.arange(2, device=l_shipmode_code.device, dtype=torch.int64)
    return group_ids, high_counts, low_counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    shipmode1: str = "MAIL",
    shipmode2: str = "SHIP",
    receipt_lo: str = "1994-01-01",
    receipt_hi: str = "1995-01-01",
    priority1: str = "1-URGENT",
    priority2: str = "2-HIGH",
) -> cudf.DataFrame:
    """
    SQL: SELECT l_shipmode, 
         SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
         SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
         FROM orders, lineitem 
         WHERE o_orderkey = l_orderkey 
         AND l_shipmode IN ('MAIL','SHIP')
         AND l_commitdate < l_receiptdate 
         AND l_shipdate < l_commitdate
         AND l_receiptdate >= '1994-01-01' 
         AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode ORDER BY l_shipmode.
    
    Description: 
      TPC-H Q12 - counts urgent vs non-urgent orders by ship mode.
      Strategy: Join orders and lineitem on orderkey, then filter on dates and shipmode.
      A fused Triton kernel processes the joined rows in a single pass:
      - Loads date columns (int32 epoch days) and checks predicates
      - Conditionally loads shipmode and priority only for rows passing date filters
      - Atomically accumulates high/low counts per shipmode group
      This fusion avoids multiple cuDF passes and intermediate materialization.
    
    Params:
      shipmode1, shipmode2 (str): allowed shipping modes (default: "MAIL", "SHIP").
      receipt_lo, receipt_hi (str): receipt date range.
      priority1, priority2 (str): high-priority order priority values.
    
    Returns: cudf.DataFrame with columns [l_shipmode, high_line_count, low_line_count], sorted.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # Pre-filter lineitem on shipmode (reduces join size)
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])]

    # Join on orderkey
    joined = li.merge(df_orders, left_on="l_orderkey", right_on="o_orderkey")

    # Encode shipmode: shipmode1=0, shipmode2=1
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    
    # Encode priority: high (priority1 or priority2) = 1, else 0
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    # Convert dates to int32 epoch days
    l_commit_t = torch.as_tensor(
        ((joined["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    l_receipt_t = torch.as_tensor(
        ((joined["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    l_ship_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy(),
        dtype=torch.int32,
    )
    shipmode_t = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int32)
    priority_t = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int32)

    # Run fused kernel
    group_ids, high_counts, low_counts = _query_core(
        shipmode_t,
        priority_t,
        l_commit_t,
        l_receipt_t,
        l_ship_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    # Decode results: group 0 -> shipmode1, group 1 -> shipmode2
    names = [shipmode1, shipmode2]  # index 0 -> shipmode1, 1 -> shipmode2
    ordered = sorted(range(2), key=lambda i: names[i])
    hc_host = high_counts.cpu().tolist()
    lc_host = low_counts.cpu().tolist()

    result = cudf.DataFrame({
        "l_shipmode": [names[i] for i in ordered],
        "high_line_count": [hc_host[i] for i in ordered],
        "low_line_count": [lc_host[i] for i in ordered],
    })
    return result
