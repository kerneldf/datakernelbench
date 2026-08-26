import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd
import cupy as cp

# ---------------------------------------------------------------------------
# Triton kernel source written to disk at import time
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w  in [4, 8]
        for s  in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q4_mark_late_lines(
    l_orderkey_ptr,
    l_commitdate_ptr,
    l_receiptdate_ptr,
    out_ptr,           # bitmap: 1 bit per l_orderkey value (size = max_orderkey+1 bits -> int32 words)
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Pass 1: scan lineitem once.
    For each row where commitdate < receiptdate, atomically set a bit in the
    bitmap indexed by l_orderkey.
    We use int32 words (32 bits each).
    """
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    commit  = tl.load(l_commitdate_ptr  + offs, mask=mask, other=1)
    receipt = tl.load(l_receiptdate_ptr + offs, mask=mask, other=0)
    keep    = mask & (commit < receipt)

    okey = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    word_idx = okey >> 5          # divide by 32
    bit_idx  = okey & 31          # mod 32
    bit_val  = 1 << bit_idx
    tl.atomic_or(out_ptr + word_idx, bit_val, mask=keep)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w  in [4, 8]
        for s  in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _q4_count_orders(
    o_orderkey_ptr,
    o_orderdate_ptr,
    o_priority_ptr,
    bitmap_ptr,
    counts_ptr,
    date_lo,
    date_hi,
    n_elements,
    num_priorities,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Pass 2: scan orders once.
    For each order in the date range whose orderkey bit is set in bitmap,
    atomically increment the count for that priority code.
    num_priorities is expected to be small (<=10 in TPC-H).
    """
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    odate = tl.load(o_orderdate_ptr + offs, mask=mask, other=date_hi)
    in_range = mask & (odate >= date_lo) & (odate < date_hi)

    okey = tl.load(o_orderkey_ptr + offs, mask=in_range, other=0)
    word_idx = okey >> 5
    bit_idx  = okey & 31
    word_val = tl.load(bitmap_ptr + word_idx, mask=in_range, other=0)
    bit_set   = (word_val >> bit_idx) & 1
    has_late  = in_range & (bit_set != 0)

    prio = tl.load(o_priority_ptr + offs, mask=has_late, other=0)
    # Per-priority atomic increment
    # num_priorities is small; iterate over each active lane
    # Use tl.atomic_add per lane
    tl.atomic_add(counts_ptr + prio, 1, mask=has_late)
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


# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------

def _launch_mark_late_lines(
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    bitmap: torch.Tensor,
) -> None:
    """
    Launch Pass-1 kernel: sets bitmap bits for orderkeys with late lineitems.
    bitmap must be pre-zeroed int32 tensor of size ceil(max_orderkey+1, 32)/32.
    Memory-bound: one fused pass over lineitem (commitdate, receiptdate, orderkey).
    """
    n = l_orderkey.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q4_mark_late_lines[grid](
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        bitmap,
        n,
    )


def _launch_count_orders(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_priority_codes: torch.Tensor,
    bitmap: torch.Tensor,
    counts: torch.Tensor,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> None:
    """
    Launch Pass-2 kernel: counts orders per priority that match date range and
    have an entry in the bitmap (EXISTS subquery).
    Memory-bound: one fused pass over orders.
    """
    n = o_orderkey.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q4_count_orders[grid](
        o_orderkey,
        o_orderdate_days,
        o_priority_codes,
        bitmap,
        counts,
        date_lo_days,
        date_hi_days,
        n,
        num_priorities,
    )


# ---------------------------------------------------------------------------
# run_query
# ---------------------------------------------------------------------------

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
                AND l_commitdate < l_receiptdate)
        GROUP BY o_orderpriority
        ORDER BY o_orderpriority;

    Description:
        TPC-H Q4 – Counts orders per priority within a date range where at
        least one lineitem was delivered late (commitdate < receiptdate).

        Hot path uses **two fused Triton passes** (memory-bound):
          Pass 1 (lineitem): one kernel scans commitdate+receiptdate+orderkey
                             and sets a bit-per-orderkey in a compact int32
                             bitmap via tl.atomic_or.  No intermediate arrays.
          Pass 2 (orders):   one kernel scans orderdate+orderkey+priority,
                             checks the date range, probes the bitmap, and
                             accumulates per-priority counts via tl.atomic_add.

        This avoids torch.unique + torch.isin (two extra passes + sort) from
        the reference and reduces HBM traffic by fusing filter+agg in each
        pass.  cuDF is only used for I/O and string→category encoding of the
        small priority dimension.

    Params:
        tables   : dict with at least 'orders' and 'lineitem' cuDF DataFrames.
        date_lo  : inclusive lower bound for o_orderdate (default '1993-07-01').
        date_hi  : exclusive upper bound for o_orderdate (default '1993-10-01').
    """
    df_orders   = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # ------------------------------------------------------------------ #
    # Encode o_orderpriority as category (cuDF, tiny dim)                 #
    # ------------------------------------------------------------------ #
    priority_cat        = df_orders["o_orderpriority"].astype("category")
    priority_codes_ser  = priority_cat.cat.codes          # int16/int32
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities      = len(priority_categories)

    # ------------------------------------------------------------------ #
    # Build GPU tensors                                                   #
    # ------------------------------------------------------------------ #
    # orders
    o_orderkey_t = torch.as_tensor(
        df_orders["o_orderkey"].to_cupy(), dtype=torch.int32
    )
    o_orderdate_days_t = torch.as_tensor(
        (df_orders["o_orderdate"].astype("int64") // 86400).astype("int32").to_cupy(),
        dtype=torch.int32,
    )
    o_priority_codes_t = torch.as_tensor(
        priority_codes_ser.to_cupy(), dtype=torch.int32
    )

    # lineitem
    l_orderkey_t = torch.as_tensor(
        df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int32
    )
    l_commitdate_days_t = torch.as_tensor(
        (df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32").to_cupy(),
        dtype=torch.int32,
    )
    l_receiptdate_days_t = torch.as_tensor(
        (df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32").to_cupy(),
        dtype=torch.int32,
    )

    # ------------------------------------------------------------------ #
    # Bitmap: one bit per possible orderkey value                         #
    # TPC-H SF10: max orderkey = 15,000,000 * 4 = 60,000,000 (sparse)   #
    # ceil(60,000,001 / 32) int32 words ≈ 1.875M words ≈ 7.5 MB          #
    # ------------------------------------------------------------------ #
    max_okey   = int(o_orderkey_t.max().item())
    max_lkey   = int(l_orderkey_t.max().item())
    max_key    = max(max_okey, max_lkey)
    bitmap_words = (max_key >> 5) + 1  # number of int32 words needed
    bitmap = torch.zeros(bitmap_words, dtype=torch.int32,
                         device=o_orderkey_t.device)

    # ------------------------------------------------------------------ #
    # Pass 1: mark late lineitem orderkeys in bitmap                      #
    # ------------------------------------------------------------------ #
    _launch_mark_late_lines(
        l_orderkey_t,
        l_commitdate_days_t,
        l_receiptdate_days_t,
        bitmap,
    )

    # ------------------------------------------------------------------ #
    # Pass 2: count orders per priority                                   #
    # ------------------------------------------------------------------ #
    counts = torch.zeros(num_priorities, dtype=torch.int32,
                         device=o_orderkey_t.device)
    _launch_count_orders(
        o_orderkey_t,
        o_orderdate_days_t,
        o_priority_codes_t,
        bitmap,
        counts,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    # ------------------------------------------------------------------ #
    # Assemble result (tiny: num_priorities rows, CPU-side OK)            #
    # ------------------------------------------------------------------ #
    counts_host = counts.cpu().tolist()

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_categories, dtype="object"),
        "order_count":     cudf.Series(counts_host,         dtype="int64"),
    })

    # Keep only groups with non-zero count (matches reference nz filter)
    result = result[result["order_count"] > 0]
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
