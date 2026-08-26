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
    reset_to_zero=["exists_ptr"],
)
@triton.jit
def _mark_late_orders_kernel(
    l_orderkey_ptr, l_commit_ptr, l_receipt_ptr,
    exists_ptr, key_min, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    commit = tl.load(l_commit_ptr + offs, mask=mask, other=0)
    receipt = tl.load(l_receipt_ptr + offs, mask=mask, other=0)
    keep = mask & (commit < receipt)
    okey = tl.load(l_orderkey_ptr + offs, mask=keep, other=0)
    idx = okey - key_min
    # write 1 to exists_ptr[idx] for kept rows
    tl.store(exists_ptr + idx, tl.full([BLOCK_SIZE], 1, tl.int8), mask=keep)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["counts_ptr"],
)
@triton.jit
def _count_orders_kernel(
    o_orderkey_ptr, o_orderdate_ptr, o_priority_ptr,
    exists_ptr, counts_ptr,
    date_lo, date_hi, key_min, num_priorities,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    odate = tl.load(o_orderdate_ptr + offs, mask=mask, other=date_hi)
    okey = tl.load(o_orderkey_ptr + offs, mask=mask, other=0)
    idx = okey - key_min
    flag = tl.load(exists_ptr + idx, mask=mask, other=0)
    keep = mask & (odate >= date_lo) & (odate < date_hi) & (flag != 0)
    pr = tl.load(o_priority_ptr + offs, mask=keep, other=0)
    # one atomic per lane (small group count, manageable contention)
    # use loop over priorities to avoid per-lane atomic
    for p in tl.static_range(0, 16):
        if p < num_priorities:
            hit = keep & (pr == p)
            cnt = tl.sum(tl.where(hit, 1, 0).to(tl.int64))
            tl.atomic_add(counts_ptr + p, cnt)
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


def run_query(
    tables: dict[str, cudf.DataFrame],
    date_lo: str = "1993-07-01",
    date_hi: str = "1993-10-01",
) -> cudf.DataFrame:
    """
    SQL: SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE
         o_orderdate >= '1993-07-01' AND o_orderdate < '1993-10-01' AND EXISTS
         (SELECT * FROM lineitem WHERE l_orderkey=o_orderkey AND l_commitdate<l_receiptdate)
         GROUP BY o_orderpriority ORDER BY o_orderpriority.

    Description: TPC-H Q4. Two fused Triton passes:
      (1) scan lineitem, mark exists[orderkey - key_min]=1 where commit<receipt.
      (2) scan orders, filter by date + exists flag, accumulate per-priority counts
          using a static loop (6 priorities) to avoid per-lane atomics.
      Priority strings handled by cuDF categorical (small dim).

    Params:
        date_lo: inclusive lower bound for o_orderdate.
        date_hi: exclusive upper bound for o_orderdate.
    """
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]

    date_lo_days = int(pd.to_datetime(date_lo).timestamp() // 86400)
    date_hi_days = int(pd.to_datetime(date_hi).timestamp() // 86400)

    # Encode priority as categorical (small dim, host op)
    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
    priority_categories = priority_cat.cat.categories.to_pandas().tolist()
    num_priorities = len(priority_categories)

    # Tensors
    o_orderkey = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_orderdate = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    o_priority = torch.as_tensor(priority_codes.to_cupy(), dtype=torch.int32)

    l_orderkey = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_commit = torch.as_tensor(
        ((df_lineitem["l_commitdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )
    l_receipt = torch.as_tensor(
        ((df_lineitem["l_receiptdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    device = o_orderkey.device

    # exists table indexed by orderkey - key_min (dense range in TPC-H)
    key_min = int(o_orderkey.min().item())
    key_max = int(o_orderkey.max().item())
    # lineitem keys also need to fit; clamp by computing range covering both
    lk_min = int(l_orderkey.min().item())
    lk_max = int(l_orderkey.max().item())
    key_min = min(key_min, lk_min)
    key_max = max(key_max, lk_max)
    n_keys = key_max - key_min + 1

    exists = torch.zeros(n_keys, dtype=torch.int8, device=device)
    counts = torch.zeros(max(num_priorities, 1), dtype=torch.int64, device=device)

    n_line = l_orderkey.numel()
    grid_l = lambda meta: (triton.cdiv(n_line, meta["BLOCK_SIZE"]),)
    _K._mark_late_orders_kernel[grid_l](
        l_orderkey, l_commit, l_receipt,
        exists, key_min, n_line,
    )

    n_ord = o_orderkey.numel()
    grid_o = lambda meta: (triton.cdiv(n_ord, meta["BLOCK_SIZE"]),)
    _K._count_orders_kernel[grid_o](
        o_orderkey, o_orderdate, o_priority,
        exists, counts,
        date_lo_days, date_hi_days, key_min, num_priorities,
        n_ord,
    )

    counts_host = counts[:num_priorities].cpu().tolist()
    rows = [
        (priority_categories[i], counts_host[i])
        for i in range(num_priorities)
        if counts_host[i] > 0
    ]
    rows.sort(key=lambda r: r[0])
    if rows:
        prios = [r[0] for r in rows]
        cnts = [r[1] for r in rows]
    else:
        prios = []
        cnts = []

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(prios, dtype="object"),
        "order_count": cudf.Series(cnts, dtype="int64"),
    })
    return result
