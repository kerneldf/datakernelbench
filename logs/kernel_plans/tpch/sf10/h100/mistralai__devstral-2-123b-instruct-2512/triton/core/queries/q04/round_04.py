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
    key=["n_orders", "n_lineitems"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _filter_exist_group_kernel(
    orderkey_ptr, orderdate_ptr, priority_ptr,
    linekey_ptr, commitdate_ptr, receiptdate_ptr,
    date_lo: tl.constexpr, date_hi: tl.constexpr,
    out_ptr,
    n_orders: tl.constexpr, n_lineitems: tl.constexpr,
    num_priorities: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_orders

    orderkey = tl.load(orderkey_ptr + offs, mask=mask, other=-1)
    orderdate = tl.load(orderdate_ptr + offs, mask=mask, other=date_hi)
    priority = tl.load(priority_ptr + offs, mask=mask, other=0)

    keep_date = mask & (orderdate >= date_lo) & (orderdate < date_hi)
    orderkey_valid = tl.where(keep_date, orderkey, -1)

    for offs_line in range(0, n_lineitems, BLOCK_SIZE):
        lane = tl.arange(0, BLOCK_SIZE)
        linear_idx = offs_line + lane

        linekey = tl.load(linekey_ptr + linear_idx, mask=(linear_idx < n_lineitems), other=-1)
        commitdate = tl.load(commitdate_ptr + linear_idx, mask=(linear_idx < n_lineitems), other=0)
        receiptdate = tl.load(receiptdate_ptr + linear_idx, mask=(linear_idx < n_lineitems), other=0)

        cond = (commitdate < receiptdate) & (linekey == orderkey_valid[:, None])
        any_true = tl.maximum(cond, axis=1)
        exist_mask = any_true > 0
        keep = keep_date & exist_mask

        bin = tl.where(keep, priority, 0)
        cnt = tl.where(mask & (bin < num_priorities), 1, 0)
        base = bin * BLOCK_SIZE
        idx = base + tl.arange(0, BLOCK_SIZE)
        tl.atomic_add(out_ptr, idx[:num_priorities], cnt[:num_priorities], mask=(bin < num_priorities) & mask)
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

def _launch_q4(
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

    n_orders = o_orderkey.numel()
    n_lineitems = l_orderkey.numel()

    out = torch.zeros(num_priorities, dtype=torch.int64, device=o_orderkey.device)

    grid = lambda meta: (triton.cdiv(n_orders, meta["BLOCK_SIZE"]),)
    _K._filter_exist_group_kernel[grid](
        o_orderkey, o_orderdate_days, o_orderpriority_codes,
        l_orderkey, l_commitdate_days, l_receiptdate_days,
        date_lo_days, date_hi_days,
        out,
        n_orders, n_lineitems, num_priorities
    )

    priority_ids = torch.arange(num_priorities, device=out.device, dtype=torch.int64)
    nz = out > 0
    return priority_ids[nz], out[nz]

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
    return _launch_q4(
        o_orderkey,
        o_orderdate_days,
        o_orderpriority_codes,
        l_orderkey,
        l_commitdate_days,
        l_receiptdate_days,
        date_lo_days,
        date_hi_days,
        num_priorities,
    )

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

    priority_cat = df_orders["o_orderpriority"].astype("category")
    priority_codes = priority_cat.cat.codes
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

    priority_ids_host = priority_ids_t.cpu().tolist()
    priority_strs = [priority_categories[i] for i in priority_ids_host]

    result = cudf.DataFrame({
        "o_orderpriority": cudf.Series(priority_strs, dtype="object"),
        "order_count": counts_t,
    })
    result = result.sort_values("o_orderpriority").reset_index(drop=True)
    return result
