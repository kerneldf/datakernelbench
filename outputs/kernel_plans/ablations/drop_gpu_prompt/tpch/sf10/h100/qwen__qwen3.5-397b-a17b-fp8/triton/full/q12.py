import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import triton.language as tl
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
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q12_kernel(
    shipmode_ptr,
    priority_ptr,
    commit_ptr,
    receipt_ptr,
    ship_ptr,
    out_ptr,
    receipt_lo,
    receipt_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Load data
    shipmode = tl.load(shipmode_ptr + offs, mask=mask, other=0)
    priority = tl.load(priority_ptr + offs, mask=mask, other=0)
    commit = tl.load(commit_ptr + offs, mask=mask, other=0)
    receipt = tl.load(receipt_ptr + offs, mask=mask, other=0)
    ship = tl.load(ship_ptr + offs, mask=mask, other=0)

    # Predicates
    # l_commitdate < l_receiptdate
    pred1 = commit < receipt
    # l_shipdate < l_commitdate
    pred2 = ship < commit
    # l_receiptdate >= receipt_lo
    pred3 = receipt >= receipt_lo
    # l_receiptdate < receipt_hi
    pred4 = receipt < receipt_hi

    keep = mask & pred1 & pred2 & pred3 & pred4

    # Calculate bucket index
    # shipmode: 0=MAIL, 1=SHIP
    # priority: 1=High, 0=Low
    # Output layout: [MAIL_HIGH, SHIP_HIGH, MAIL_LOW, SHIP_LOW]
    # idx = shipmode + 2 * (1 - priority)
    # If priority=1 (High): idx = shipmode + 0 -> 0 or 1
    # If priority=0 (Low): idx = shipmode + 2 -> 2 or 3
    idx = shipmode + 2 * (1 - priority)

    # Accumulate counts per bucket for this block
    # We have 4 buckets. Compute sum for each.
    acc = tl.where(keep, 1, 0)

    # Bucket 0: MAIL_HIGH (shipmode=0, priority=1)
    is_0 = (idx == 0)
    count_0 = tl.sum(tl.where(is_0, acc, 0))
    tl.atomic_add(out_ptr, count_0)

    # Bucket 1: SHIP_HIGH (shipmode=1, priority=1)
    is_1 = (idx == 1)
    count_1 = tl.sum(tl.where(is_1, acc, 0))
    tl.atomic_add(out_ptr + 1, count_1)

    # Bucket 2: MAIL_LOW (shipmode=0, priority=0)
    is_2 = (idx == 2)
    count_2 = tl.sum(tl.where(is_2, acc, 0))
    tl.atomic_add(out_ptr + 2, count_2)

    # Bucket 3: SHIP_LOW (shipmode=1, priority=0)
    is_3 = (idx == 3)
    count_3 = tl.sum(tl.where(is_3, acc, 0))
    tl.atomic_add(out_ptr + 3, count_3)
'''

def _load_kernels():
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
    Fused Triton kernel for filter and aggregation.
    Replaces eager PyTorch masking and scatter_add.
    """
    n = l_shipmode_code.numel()
    # Output: [MAIL_HIGH, SHIP_HIGH, MAIL_LOW, SHIP_LOW]
    out = torch.zeros(4, dtype=torch.int64, device=l_shipmode_code.device)
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    _K._q12_kernel[grid](
        l_shipmode_code,
        o_orderpriority_high,
        l_commitdate,
        l_receiptdate,
        l_shipdate,
        out,
        receipt_lo_days,
        receipt_hi_days,
        n,
    )
    
    # Split output to match reference return signature
    # high_counts: [MAIL_HIGH, SHIP_HIGH]
    # low_counts: [MAIL_LOW, SHIP_LOW]
    high_counts = out[0:2]
    low_counts = out[2:4]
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
    SQL: SELECT l_shipmode, SUM(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
         SUM(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
         FROM orders, lineitem WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL','SHIP')
         AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
         AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01'
         GROUP BY l_shipmode ORDER BY l_shipmode;
    Description: TPC-H Q12 - counts urgent vs non-urgent orders by ship mode.
                 Uses cuDF for join/string handling, Triton for fused filter+aggregate.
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
    # Ensure shipmode1 maps to 0, shipmode2 maps to 1
    shipmode_code = (joined["l_shipmode"] == shipmode2).astype("int32")
    
    # Encode priority: 1 if high, 0 if low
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
