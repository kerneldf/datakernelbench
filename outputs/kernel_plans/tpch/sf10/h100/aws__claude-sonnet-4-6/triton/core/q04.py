import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source — written to disk so @triton.jit is valid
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
def _q4_mark_late_kernel(
    l_orderkey_ptr,
    l_commitdate_ptr,
    l_receiptdate_ptr,
    out_ptr,          # int32 bitmap / flag per unique orderkey — we use atomic OR on a hash table
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Mark orderkeys where commitdate < receiptdate.
    We write 1 to out_ptr[orderkey % capacity] using atomic_add so the host
    can check existence. (Bloom-filter style; host verifies.)
    Actually: we use a simple int32 presence array indexed by orderkey.
    out_ptr must be zeroed and sized max_orderkey+1.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    commit  = tl.load(l_commitdate_ptr  + offs, mask=mask, other=1)
    receipt = tl.load(l_receiptdate_ptr + offs, mask=mask, other=0)
    keep = mask & (commit < receipt)
    okey = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    # atomic_add 1 into presence array; presence[okey] > 0 means exists
    tl.atomic_add(out_ptr + okey, tl.where(keep, 1, 0), mask=keep)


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
def _q4_count_kernel(
    o_orderkey_ptr,
    o_orderdate_ptr,
    o_priority_ptr,
    presence_ptr,
    counts_ptr,
    date_lo,
    date_hi,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    For each order: if date in [date_lo, date_hi) AND presence[orderkey] > 0,
    atomically increment counts_ptr[priority_code].
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    odate = tl.load(o_orderdate_ptr + offs, mask=mask, other=date_hi)
    date_ok = mask & (odate >= date_lo) & (odate < date_hi)
    okey = tl.load(o_orderkey_ptr + offs, mask=date_ok, other=0)
    pres = tl.load(presence_ptr + okey, mask=date_ok, other=0)
    exists_ok = date_ok & (pres > 0)
    prio = tl.load(o_priority_ptr + offs, mask=exists_ok, other=0)
    tl.atomic_add(counts_ptr + prio, tl.where(exists_ok, 1, 0), mask=exists_ok)
'''

# ---------------------------------------------------------------------------
# Load kernels from disk
# ---------------------------------------------------------------------------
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
def _launch_mark_late(
    l_orderkey: torch.Tensor,
    l_commitdate_days: torch.Tensor,
    l_receiptdate_days: torch.Tensor,
    max_orderkey: int,
) -> torch.Tensor:
    """
    Returns an int32 presence tensor of size max_orderkey+1.
    presence[k] > 0 iff orderkey k has at least one late lineitem.
    Runs one fused Triton kernel (memory-bound scan).
    """
    n = l_orderkey.numel()
    presence = torch.zeros(max_orderkey + 1, dtype=torch.int32, device=l_orderkey.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q4_mark_late_kernel[grid](
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        presence,
        n,
    )
    return presence


def _launch_count_orders(
    o_orderkey: torch.Tensor,
    o_orderdate_days: torch.Tensor,
    o_priority_codes: torch.Tensor,
    presence: torch.Tensor,
    num_priorities: int,
    date_lo_days: int,
    date_hi_days: int,
) -> torch.Tensor:
    """
    Returns int32 counts tensor of size num_priorities.
    One fused Triton kernel: date-filter + existence-check + priority bincount.
    """
    n = o_orderkey.numel()
    counts = torch.zeros(num_priorities, dtype=torch.int32, device=o_orderkey.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q4_count_kernel[grid](
        o_orderkey,
        o_orderdate_days,
        o_priority_codes,
        presence,
        counts,
        date_lo_days,
        date_hi_days,
        n,
    )
    return counts

# ---------------------------------------------------------------------------
# _query_core  (public API — same signature as reference)
# ---------------------------------------------------------------------------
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
    Optimized TPC-H Q4 core using two fused Triton kernels:

    1. _q4_mark_late_kernel  (lineitem scan, memory-bound):
       Single pass over lineitem — load commitdate + receiptdate, filter
       commit < receipt, atomic-mark presence array indexed by orderkey.
       Avoids torch.unique + torch.isin (two extra HBM passes).

    2. _q4_count_kernel  (orders scan, memory-bound):
       Single pass over orders — date-filter in-register, presence lookup,
       atomic-add to small counts array (num_priorities entries).
       Avoids boolean gather + bincount as separate kernels.

    Both kernels are fused filter→aggregate with no intermediate tensors.
    """
    # Determine presence array size from max orderkey
    max_okey = int(o_orderkey.max().item())
    max_lkey = int(l_orderkey.max().item())
    max_key = max(max_okey, max_lkey)

    # Kernel 1: mark late lineitems
    presence = _launch_mark_late(
        l_orderkey.to(torch.int64),
        l_commitdate_days,
        l_receiptdate_days,
        max_key,
    )

    # Kernel 2: count qualifying orders per priority
    counts_int = _launch_count_orders(
        o_orderkey.to(torch.int64),
        o_orderdate_days,
        o_orderpriority_codes.to(torch.int32),
        presence,
        num_priorities,
        date_lo_days,
        date_hi_days,
    )

    counts = counts_int.to(torch.int64)
    priority_ids = torch.arange(num_priorities, device=counts.device, dtype=torch.int64)

    # Keep only non-zero groups
    nz = counts > 0
    return priority_ids[nz], counts[nz]

# ---------------------------------------------------------------------------
# run_query — verbatim from reference
# ---------------------------------------------------------------------------
def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE o_orderdate >= CAST('1993-07-01' AS date) AND o_orderdate < CAST('1993-10-01' AS date) AND EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) GROUP BY o_orderpriority ORDER BY o_orderpriority;
    Description: TPC-H Q4 - Counts orders per priority within a date range where at least one lineitem shipped late (commit before receipt).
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
