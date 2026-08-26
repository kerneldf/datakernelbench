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
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
)
@triton.jit
def _mark_late_orderkeys_kernel(
    l_orderkey_ptr,
    l_commitdate_ptr,
    l_receiptdate_ptr,
    flag_ptr,           # uint8 flag array indexed by orderkey-min_orderkey
    min_orderkey,       # i64 scalar offset
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    commit = tl.load(l_commitdate_ptr + offs, mask=mask, other=0)
    receipt = tl.load(l_receiptdate_ptr + offs, mask=mask, other=0)
    keep = mask & (commit < receipt)
    okey = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    idx = okey - min_orderkey
    # Write 1 to flag[idx] for kept lanes. Multiple writes of 1 are idempotent.
    tl.store(flag_ptr + idx, tl.full([BLOCK_SIZE], 1, tl.uint8), mask=keep)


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
def _orders_count_kernel(
    o_orderkey_ptr,
    o_orderdate_ptr,
    o_priority_ptr,
    flag_ptr,
    min_orderkey,
    flag_len,
    date_lo,
    date_hi,
    counts_ptr,         # i64 counts[NUM_PRIORITIES]
    n_elements,
    NUM_PRIORITIES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    odate = tl.load(o_orderdate_ptr + offs, mask=mask, other=0)
    date_keep = mask & (odate >= date_lo) & (odate < date_hi)

    okey = tl.load(o_orderkey_ptr + offs, mask=date_keep, other=0)
    idx = okey - min_orderkey
    in_range = (idx >= 0) & (idx < flag_len)
    flag_load_mask = date_keep & in_range
    flag = tl.load(flag_ptr + idx, mask=flag_load_mask, other=tl.cast(0, tl.uint8))
    keep = flag_load_mask & (flag != 0)

    prio = tl.load(o_priority_ptr + offs, mask=keep, other=0)

    # Per-priority bincount via static loop (NUM_PRIORITIES is small, e.g. 5)
    for p in tl.static_range(0, NUM_PRIORITIES):
        match = keep & (prio == p)
        c = tl.sum(tl.where(match, 1, 0).to(tl.int64))
        tl.atomic_add(counts_ptr + p, c)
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
    Triton fused hot path for TPC-H Q4.

    Strategy (memory-bound):
      Pass 1: scan lineitem; for rows where commit < receipt, set a 1-byte flag
              at flag[orderkey - min_orderkey]. Avoids torch.unique + isin.
      Pass 2: scan orders; apply date range filter, look up flag, and atomically
              accumulate per-priority counts in a small int64 counts buffer.

    Both passes are single-launch fused kernels. The flag table is sized to
    (max_orderkey - min_orderkey + 1) bytes; for SF10 orders this is ~60 MB,
    which fits comfortably in HBM.
    """
    device = o_orderkey.device

    # Build dense flag array sized to orderkey range.
    if o_orderkey.numel() == 0:
        priority_ids = torch.arange(num_priorities, device=device, dtype=torch.int64)
        counts = torch.zeros(num_priorities, device=device, dtype=torch.int64)
        nz = counts > 0
        return priority_ids[nz], counts[nz]

    min_ok = int(o_orderkey.min().item())
    max_ok = int(o_orderkey.max().item())
    flag_len = max_ok - min_ok + 1
    flag = torch.zeros(flag_len, dtype=torch.uint8, device=device)

    n_line = l_orderkey.numel()
    if n_line > 0:
        grid1 = lambda meta: (triton.cdiv(n_line, meta["BLOCK_SIZE"]),)
        _K._mark_late_orderkeys_kernel[grid1](
            l_orderkey,
            l_commitdate_days,
            l_receiptdate_days,
            flag,
            min_ok,
            n_line,
        )

    counts = torch.zeros(num_priorities, dtype=torch.int64, device=device)
    n_ord = o_orderkey.numel()
    grid2 = lambda meta: (triton.cdiv(n_ord, meta["BLOCK_SIZE"]),)
    _K._orders_count_kernel[grid2](
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        flag,
        min_ok,
        flag_len,
        date_lo_days,
        date_hi_days,
        counts,
        n_ord,
        NUM_PRIORITIES=num_priorities,
    )

    priority_ids = torch.arange(num_priorities, device=device, dtype=torch.int64)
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
