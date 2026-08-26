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
def _q12_kernel(
    shipmode_ptr,
    priority_ptr,
    commit_ptr,
    receipt_ptr,
    ship_ptr,
    receipt_lo,
    receipt_hi,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    # Load all columns in one pass (memory-bound optimization)
    shipmode = tl.load(shipmode_ptr + offs, mask=mask, other=0)
    priority = tl.load(priority_ptr + offs, mask=mask, other=0)
    commit = tl.load(commit_ptr + offs, mask=mask, other=receipt_hi)
    receipt = tl.load(receipt_ptr + offs, mask=mask, other=receipt_hi)
    ship = tl.load(ship_ptr + offs, mask=mask, other=receipt_hi)
    
    # Apply all predicates in registers (fused filter)
    keep = (
        mask
        & (commit < receipt)
        & (ship < commit)
        & (receipt >= receipt_lo)
        & (receipt < receipt_hi)
    )
    
    # Accumulate 4 counters: [high_MAIL, low_MAIL, high_SHIP, low_SHIP]
    # shipmode: 0=MAIL, 1=SHIP; priority: 1=high, 0=low
    is_mail = shipmode == 0
    is_ship = shipmode == 1
    is_high = priority == 1
    is_low = priority == 0
    
    high_mail = tl.sum(tl.where(keep & is_mail & is_high, 1, 0).to(tl.int64))
    low_mail = tl.sum(tl.where(keep & is_mail & is_low, 1, 0).to(tl.int64))
    high_ship = tl.sum(tl.where(keep & is_ship & is_high, 1, 0).to(tl.int64))
    low_ship = tl.sum(tl.where(keep & is_ship & is_low, 1, 0).to(tl.int64))
    
    # Atomic add to global counters (one kernel pass vs multiple torch ops)
    tl.atomic_add(out_ptr, high_mail)
    tl.atomic_add(out_ptr + 1, low_mail)
    tl.atomic_add(out_ptr + 2, high_ship)
    tl.atomic_add(out_ptr + 3, low_ship)
'''


def _load_kernels():
    """Load Triton kernels from temp file (required for @triton.jit)."""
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
    Fused Triton kernel for TPC-H Q12 filter + project + aggregate.
    
    GPU: Single Triton kernel loads 5 columns, applies 4 predicates,
    accumulates 4 counters (2 shipmodes x 2 priorities) in one HBM pass.
    
    Why faster than reference:
    - Fusion: One kernel instead of mask + index + scatter_add (3+ passes)
    - Memory-bound: Reduces HBM traffic by avoiding intermediate tensors
    - Register predicates: All filter logic in registers, no extra loads
    
    Returns:
        group_ids: torch.Tensor([0, 1]) for MAIL, SHIP
        high_counts: torch.Tensor([high_MAIL, high_SHIP])
        low_counts: torch.Tensor([low_MAIL, low_SHIP])
    """
    n = l_shipmode_code.numel()
    out = torch.zeros(4, dtype=torch.int64, device=l_shipmode_code.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q12_kernel[grid](
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        receipt_lo_days,
        receipt_hi_days,
        out,
        n,
    )
    
    # Reshape: out = [high_MAIL, low_MAIL, high_SHIP, low_SHIP]
    high_counts = torch.stack([out[0], out[2]])  # [high_MAIL, high_SHIP]
    low_counts = torch.stack([out[1], out[3]])   # [low_MAIL, low_SHIP]
    group_ids = torch.arange(2, device=out.device, dtype=torch.int64)
    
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
           AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode
         ORDER BY l_shipmode;
    
    Description: TPC-H Q12 - counts urgent vs non-urgent orders by ship mode.
    Uses fused Triton kernel for filter+project+aggregate (one HBM pass).
    cuDF handles join and string encoding; Triton handles bulk numeric scan.
    
    Params:
      shipmode1, shipmode2 (str): allowed shipping modes (default: MAIL, SHIP).
      receipt_lo, receipt_hi (str): receipt date range (default: 1994-01-01 to 1995-01-01).
      priority1, priority2 (str): high-priority order priority values (default: 1-URGENT, 2-HIGH).
    
    Returns:
      cudf.DataFrame with columns: l_shipmode, high_line_count, low_line_count
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    receipt_lo_days = int(pd.to_datetime(receipt_lo).timestamp() // 86400)
    receipt_hi_days = int(pd.to_datetime(receipt_hi).timestamp() // 86400)

    # Pre-filter lineitem on shipmode (reduces join size)
    li = df_lineitem[df_lineitem["l_shipmode"].isin([shipmode1, shipmode2])]

    joined = li.merge(df_orders, left_on="l_orderkey", right_on="o_orderkey")

    # Encode shipmode: shipmode1=0, shipmode2=1
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    # Encode priority: 1=high (priority1 or priority2), 0=low
    priority_high = (
        (joined["o_orderpriority"] == priority1)
        | (joined["o_orderpriority"] == priority2)
    ).astype("int32")

    # Convert dates to int32 epoch days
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
