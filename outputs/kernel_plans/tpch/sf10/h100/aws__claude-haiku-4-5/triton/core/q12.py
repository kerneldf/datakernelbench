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
    commit_ptr,
    receipt_ptr,
    ship_ptr,
    date_lo,
    date_hi,
    high_ptr,
    low_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + aggregate kernel for Q12.
    - Load shipmode, priority, dates for each element
    - Apply predicates: commitment < receipt, shipment < commitment, receipt in [date_lo, date_hi)
    - Atomically add to high/low counts per shipmode group (0=MAIL, 1=SHIP)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load with safe OOB (will fail predicates if out of bounds)
    shipmode = tl.load(shipmode_ptr + offs, mask=mask, other=2)
    priority = tl.load(priority_ptr + offs, mask=mask, other=0)
    commit = tl.load(commit_ptr + offs, mask=mask, other=date_hi)
    receipt = tl.load(receipt_ptr + offs, mask=mask, other=date_hi)
    ship = tl.load(ship_ptr + offs, mask=mask, other=date_hi)
    
    # Apply filter predicates
    keep = (
        mask
        & (commit < receipt)
        & (ship < commit)
        & (receipt >= date_lo)
        & (receipt < date_hi)
    )
    
    # Conditional project: shipmode and priority only where keep is true
    shipmode_filtered = tl.where(keep, shipmode, 2)  # 2 is invalid, won't be used
    priority_filtered = tl.where(keep, priority, 0)
    
    # Process each valid group in static ranges (only 2 groups: 0=MAIL, 1=SHIP)
    for group in tl.static_range(2):
        is_group = shipmode_filtered == group
        is_high = (priority_filtered == 1) & is_group
        is_low = (priority_filtered == 0) & is_group
        
        high_count = tl.sum(tl.where(is_high, 1, 0))
        low_count = tl.sum(tl.where(is_low, 1, 0))
        
        if high_count > 0:
            tl.atomic_add(high_ptr + group, high_count)
        if low_count > 0:
            tl.atomic_add(low_ptr + group, low_count)
'''

def _load_kernels():
    """Load Triton kernels from source string into a temporary module."""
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
    shipmode_t: torch.Tensor,
    priority_t: torch.Tensor,
    commit_t: torch.Tensor,
    receipt_t: torch.Tensor,
    ship_t: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Launch the fused Q12 kernel.
    
    Returns:
      (group_ids, high_counts, low_counts) where group_ids=[0, 1], high/low_counts shape (2,)
    """
    n = shipmode_t.numel()
    device = shipmode_t.device
    
    high_counts = torch.zeros(2, dtype=torch.int64, device=device)
    low_counts = torch.zeros(2, dtype=torch.int64, device=device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q12_kernel[grid](
        shipmode_t,
        priority_t,
        commit_t,
        receipt_t,
        ship_t,
        receipt_lo_days,
        receipt_hi_days,
        high_counts,
        low_counts,
        n,
    )
    
    group_ids = torch.arange(2, device=device, dtype=torch.int64)
    return group_ids, high_counts, low_counts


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
    GPU-fused core logic for TPC-H Q12.
    
    Uses a single Triton kernel to apply all predicates and aggregate counts
    per shipmode group, avoiding multiple cuDF/PyTorch passes.
    
    Args:
      l_shipmode_code: int32 tensor, 0=MAIL, 1=SHIP
      o_orderpriority_high: int32 tensor, 1 if high-priority, 0 otherwise
      l_commitdate, l_receiptdate, l_shipdate: int32 epoch-day tensors
      receipt_lo_days, receipt_hi_days: int bounds for date range
    
    Returns:
      (group_ids, high_counts, low_counts): group_ids shape (2,), counts shape (2,)
    """
    return _launch_q12(
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        receipt_lo_days,
        receipt_hi_days,
    )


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
    SQL: SELECT l_shipmode, SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
         SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
         FROM orders, lineitem WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL','SHIP')
         AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
         AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode ORDER BY l_shipmode;
    Description: TPC-H Q12 - counts urgent vs non-urgent orders by ship mode.
    Params:
      shipmode1, shipmode2 (str): allowed shipping modes.
      receipt_lo, receipt_hi (str): receipt date range.
      priority1, priority2 (str): high-priority order priority values.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # Pre-filter lineitem on shipmode (reduces join size)
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])]

    joined = li.merge(df_orders, left_on="l_orderkey", right_on="o_orderkey")

    # Encode shipmode: MAIL=0, SHIP=1
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    l_commit_t = torch.as_tensor(
        ((joined["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receipt_t = torch.as_tensor(
        ((joined["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_ship_t = torch.as_tensor(
        ((joined["l_shipdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    shipmode_t = torch.as_tensor(shipmode_code.to_cupy(), dtype=torch.int32)
    priority_t = torch.as_tensor(priority_high.to_cupy(), dtype=torch.int32)

    group_ids, high_counts, low_counts = _query_core(
        shipmode_t,
        priority_t,
        l_commit_t,
        l_receipt_t,
        l_ship_t,
        receipt_lo_days,
        receipt_hi_days,
    )

    # Decode group ids back to strings; order alphabetically (MAIL < SHIP)
    names = [shipmode1, shipmode2]  # index 0 -> MAIL, 1 -> SHIP
    ordered = sorted(range(2), key=lambda i: names[i])
    hc_host = high_counts.cpu().tolist()
    lc_host = low_counts.cpu().tolist()

    result = cudf.DataFrame({
        "l_shipmode": [names[i] for i in ordered],
        "high_line_count": [hc_host[i] for i in ordered],
        "low_line_count": [lc_host[i] for i in ordered],
    })
    return result
