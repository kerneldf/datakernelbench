import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source – written to disk and loaded via importlib
# ---------------------------------------------------------------------------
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
    shipmode_ptr,      # int32: 0=MAIL, 1=SHIP
    priority_ptr,      # int32: 1=high, 0=low
    commitdate_ptr,    # int32 epoch days
    receiptdate_ptr,   # int32 epoch days
    shipdate_ptr,      # int32 epoch days
    receipt_lo: tl.constexpr,  # int scalar
    receipt_hi: tl.constexpr,  # int scalar
    out_ptr,           # int64[4]: high0, low0, high1, low1
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused filter + conditional accumulate for TPC-H Q12.
    One pass over all joined columns; four atomic_add updates per block.
    Memory-bound: fuses predicate evaluation and scatter-add into a single HBM sweep.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    bounds_mask = offs < n_elements

    # Load date columns with safe OOB values that fail predicates
    commitdate  = tl.load(commitdate_ptr  + offs, mask=bounds_mask, other=receipt_hi)
    receiptdate = tl.load(receiptdate_ptr + offs, mask=bounds_mask, other=receipt_lo)
    shipdate    = tl.load(shipdate_ptr    + offs, mask=bounds_mask, other=receipt_hi)

    keep = (
        bounds_mask
        & (commitdate < receiptdate)
        & (shipdate   < commitdate)
        & (receiptdate >= receipt_lo)
        & (receiptdate <  receipt_hi)
    )

    # Load shipmode and priority only for lanes that passed the date filter
    shipmode = tl.load(shipmode_ptr  + offs, mask=keep, other=0)
    priority = tl.load(priority_ptr  + offs, mask=keep, other=0)

    # Group 0 (MAIL): shipmode == 0
    grp0 = keep & (shipmode == 0)
    # Group 1 (SHIP): shipmode == 1
    grp1 = keep & (shipmode == 1)

    high0 = tl.sum(tl.where(grp0 & (priority == 1), 1, 0).to(tl.int64))
    low0  = tl.sum(tl.where(grp0 & (priority == 0), 1, 0).to(tl.int64))
    high1 = tl.sum(tl.where(grp1 & (priority == 1), 1, 0).to(tl.int64))
    low1  = tl.sum(tl.where(grp1 & (priority == 0), 1, 0).to(tl.int64))

    # out_ptr layout: [high0, low0, high1, low1]
    tl.atomic_add(out_ptr,     high0)
    tl.atomic_add(out_ptr + 1, low0)
    tl.atomic_add(out_ptr + 2, high1)
    tl.atomic_add(out_ptr + 3, low1)
'''


def _load_kernels():
    """Write _KERNEL_SOURCE to a temp file and load it as a module."""
    tmpdir = tempfile.mkdtemp(prefix="q12_triton_")
    path = os.path.join(tmpdir, "_q12_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q12_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()  # compile kernels once at import time


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------

def _launch_q12(
    shipmode_t: torch.Tensor,
    priority_t: torch.Tensor,
    commit_t: torch.Tensor,
    receipt_t: torch.Tensor,
    ship_t: torch.Tensor,
    receipt_lo_days: int,
    receipt_hi_days: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Launches the fused Triton kernel.
    Returns (high0, low0, high1, low1) as int64 scalar tensors.
    """
    n = shipmode_t.numel()
    # Output buffer: [high_MAIL, low_MAIL, high_SHIP, low_SHIP]
    out = torch.zeros(4, dtype=torch.int64, device=shipmode_t.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q12_kernel[grid](
        shipmode_t,
        priority_t,
        commit_t,
        receipt_t,
        ship_t,
        receipt_lo_days,
        receipt_hi_days,
        out,
        n,
    )
    return out[0], out[1], out[2], out[3]


# ---------------------------------------------------------------------------
# _query_core  (public API — signature fixed by level=core)
# ---------------------------------------------------------------------------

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
    Fused Triton hot path for TPC-H Q12 aggregate computation.

    What runs where
    ---------------
    * All arithmetic runs in a single Triton `@triton.jit` kernel on the GPU.
    * Five integer columns are read in one coalesced HBM sweep (memory-bound).
    * Filter predicates, conditional loads, and per-group accumulation are
      fused into one launch — no intermediate masked tensors, no eager
      scatter_add overhead.

    Why faster than reference
    -------------------------
    * Reference: 5 boolean tensor ops → mask → 2 masked indexing ops → 2
      scatter_add → CPU roundtrip = many HBM passes and kernel launches.
    * Here: one Triton launch reads all five columns once, evaluates all
      predicates in registers, and atomically accumulates four int64 counters.
    * On an H100 with 3.35 TB/s HBM3 bandwidth, eliminating redundant passes
      directly translates to lower latency for this memory-bound workload.

    Returns
    -------
    group_ids   : torch.Tensor shape [2]   — [0, 1]
    high_counts : torch.Tensor shape [2]   — high-priority counts per group
    low_counts  : torch.Tensor shape [2]   — low-priority counts per group
    """
    high0, low0, high1, low1 = _launch_q12(
        l_shipmode_code.to(torch.int32),
        o_orderpriority_high.to(torch.int32),
        l_commitdate.to(torch.int32),
        l_receiptdate.to(torch.int32),
        l_shipdate.to(torch.int32),
        receipt_lo_days,
        receipt_hi_days,
    )

    group_ids   = torch.arange(2, device=l_shipmode_code.device, dtype=torch.int64)
    high_counts = torch.stack([high0, high1])
    low_counts  = torch.stack([low0,  low1])
    return group_ids, high_counts, low_counts


# ---------------------------------------------------------------------------
# run_query  (verbatim from reference)
# ---------------------------------------------------------------------------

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
