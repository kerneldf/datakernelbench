import os
import tempfile
import importlib.util
import linecache
import cudf
import pandas as pd
import cupy as cp
import triton  # required for triton.cdiv in launch helpers


# ----------------------------------------------------------------------
# Triton kernels (written to a temporary file and loaded at import time)
# ----------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

# ------------------------------------------------------------------
# Kernel 1: set bitmap[orderkey] = 1 for lineitem rows where
#           l_commitdate < l_receiptdate
# ------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
    reset_to_zero=["bitmap_ptr"],
)
@triton.jit
def _bitmap_kernel(
    l_orderkey_ptr,          # int64 *
    l_commit_ptr,            # int32 *
    l_receipt_ptr,           # int32 *
    bitmap_ptr,              # int32 *
    n_elements,              # total rows in lineitem
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    commit = tl.load(l_commit_ptr + offs, mask=mask, other=0)
    receipt = tl.load(l_receipt_ptr + offs, mask=mask, other=0)

    keep = mask & (commit < receipt)

    orderkey = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)

    # write 1 (as int32) where predicate holds
    tl.atomic_max(bitmap_ptr + orderkey, tl.full((1,), 1, tl.int32))


# ------------------------------------------------------------------
# Kernel 2: filter orders by date and bitmap, then count per priority
# ------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=4, num_stages=2)
        for bs in [1024, 2048, 4096, 8192]
    ],
    key=["n_elements"],
    reset_to_zero=["out_counts_ptr"],
)
@triton.jit
def _agg_kernel(
    o_orderkey_ptr,          # int64 *
    o_orderdate_ptr,         # int32 *
    o_priority_ptr,          # int32 *
    date_lo,                 # int32 scalar
    date_hi,                 # int32 scalar
    bitmap_ptr,              # int32 *
    out_counts_ptr,          # int64 * (size = num_priorities)
    n_elements,              # total rows in orders
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    orderdate = tl.load(o_orderdate_ptr + offs, mask=mask, other=0)
    keep_date = mask & (orderdate >= date_lo) & (orderdate < date_hi)

    orderkey = tl.load(o_orderkey_ptr + offs, mask=keep_date, other=0)

    bitmap_val = tl.load(bitmap_ptr + orderkey, mask=keep_date, other=0)
    keep = keep_date & (bitmap_val > 0)

    priority = tl.load(o_priority_ptr + offs, mask=keep, other=0)

    inc = keep.to(tl.int64)   # 1 where matched, 0 otherwise
    tl.atomic_add(out_counts_ptr + priority, inc)
'''

def _load_kernels() -> object:
    """Write the Triton source to a temporary file and import it."""
    tmpdir = tempfile.mkdtemp(prefix="tpch_q4_triton_")
    path = os.path.join(tmpdir, "_q4_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q4_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[arg-type]
    return mod


# Load kernels once
_K = _load_kernels()


# ----------------------------------------------------------------------
# Helper launch wrappers
# ----------------------------------------------------------------------
def _launch_bitmap(
    l_orderkey: cp.ndarray,
    l_commitdate: cp.ndarray,
    l_receiptdate: cp.ndarray,
    bitmap: cp.ndarray,
) -> None:
    n = l_orderkey.size
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._bitmap_kernel[grid](
        l_orderkey,
        l_commitdate,
        l_receiptdate,
        bitmap,
        n,
    )


def _launch_agg(
    o_orderkey: cp.ndarray,
    o_orderdate: cp.ndarray,
    o_priority: cp.ndarray,
    date_lo: int,
    date_hi: int,
    bitmap: cp.ndarray,
    out_counts: cp.ndarray,
) -> None:
    n = o_orderkey.size
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._agg_kernel[grid](
        o_orderkey,
        o_orderdate,
        o_priority,
        date_lo,
        date_hi,
        bitmap,
        out_counts,
        n,
    )


# ----------------------------------------------------------------------
# Core GPU pipeline
# ----------------------------------------------------------------------
def _query_core(
    o_orderkey: cp.ndarray,
    o_orderdate_days: cp.ndarray,
    o_priority_codes: cp.ndarray,
    l_orderkey: cp.ndarray,
    l_commitdate_days: cp.ndarray,
    l_receiptdate_days: cp.ndarray,
    date_lo_days: int,
    date_hi_days: int,
    num_priorities: int,
) -> tuple[cp.ndarray, cp.ndarray]:
    """
    Fused Triton implementation of TPC‑H Q4.

    1. Build a bitmap (int32) of orderkeys that have at least one lineitem
       with l_commitdate < l_receiptdate.
    2. Scan the orders table, keep rows inside the date window and whose
       orderkey appears in the bitmap.
    3. Increment a per‑priority counter (GROUP BY).

    Returns:
        (priority_ids, counts) as cupy arrays.  Caller converts to torch/cudf.
    """
    device = o_orderkey.device

    # ---- bitmap size = max orderkey + 1 (fits in int32) ----
    max_key = int(cp.maximum(o_orderkey.max(), l_orderkey.max()).item())
    bitmap = cp.zeros(max_key + 1, dtype=cp.int32)

    _launch_bitmap(l_orderkey, l_commitdate_days, l_receiptdate_days, bitmap)

    out_counts = cp.zeros(num_priorities, dtype=cp.int64)
    _launch_agg(
        o_orderkey,
        o_orderdate_days,
        o_priority_codes,
        date_lo_days,
        date_hi_days,
        bitmap,
        out_counts,
    )

    nz = out_counts > 0
    priority_ids = cp.arange(num_priorities, dtype=cp.int64)[nz]
    counts = out_counts[nz]
    return priority_ids, counts


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count
         FROM orders
         WHERE o_orderdate >= CAST('1993-07-01' AS date)
           AND o_orderdate < CAST('1993-10-01' AS date)
           AND EXISTS (SELECT *
                       FROM lineitem
                       WHERE l_orderkey = o_orderkey
                         AND l_commitdate < l_receiptdate)
         GROUP BY o_orderpriority
         ORDER BY o_orderpriority;

    Description:
        * The entire heavy work (filtering, semi‑join, and GROUP BY) is
          performed inside two fused Triton kernels, eliminating the many
          intermediate tensor allocations of the reference plan.
        * cuDF is only used for lightweight metadata handling (categorical
          encoding of the priority column) and final result construction.

    Params:
        date_lo (str): inclusive lower bound for o_orderdate (YYYY‑MM‑DD).
        date_hi (str): exclusive upper bound for o_orderdate.
    """
    # ------------------------------------------------------------------
    # Table references
    # ------------------------------------------------------------------
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    # ------------------------------------------------------------------
    # Convert date bounds to int32 epoch‑days (no timezones)
    # ------------------------------------------------------------------
    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # ------------------------------------------------------------------
    # Encode order priority as categorical integer codes
    # ------------------------------------------------------------------
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes  # int32
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # ------------------------------------------------------------------
    # Convert necessary columns to CuPy (GPU) arrays
    # ------------------------------------------------------------------
    o_orderkey_cu = df_orders["o_orderkey"].to_cupy()
    o_orderdate_cu = ((df_orders["o_orderdate"].astype("int64") // 86400)
                      .astype("int32")).to_cupy()
    o_priority_cu = priority_codes.to_cupy()

    l_orderkey_cu = df_lineitem["l_orderkey"].to_cupy()
    l_commit_cu = ((df_lineitem["l_commitdate"].astype("int64") // 86400)
                   .astype("int32")).to_cupy()
    l_receipt_cu = ((df_lineitem["l_receiptdate"].astype("int64") // 86400)
                    .astype("int32")).to_cupy()

    # ------------------------------------------------------------------
    # Execute fused GPU pipeline
    # ------------------------------------------------------------------
    priority_ids_cu, counts_cu = _query_core(
        o_orderkey_cu,
        o_orderdate_cu,
        o_priority_cu,
        l_orderkey_cu,
        l_commit_cu,
        l_receipt_cu,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

    # ------------------------------------------------------------------
    # Build final cuDF result (small enough for CPU side)
    # ------------------------------------------------------------------
    priority_ids_host = priority_ids_cu.get().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": cp.asarray(counts_cu),  # cuDF will accept cupy array
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
